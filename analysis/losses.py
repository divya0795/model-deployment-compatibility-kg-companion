#!/usr/bin/env python3
"""RQ1, second part: releases that stop loading published files. The census files serve as a test suite that is never executed: for every file and every pair of consecutive releases, accepted before and refused after.
-> results/losses.json (one entry per release, architecture and reason; with the release that accepts the files again, if any)"""
import collections, json, os, re, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path[:0] = [f"{ROOT}/kg", f"{ROOT}/exec"]
from contract import DEMANDS, utc, violations
import two_sided as W
import datetime as D
H = W.H; N = W.N; SIDE2 = set(DEMANDS.values()); t = lambda i: D.datetime.fromisoformat(utc(H.date[i])); E = collections.defaultdict(list); files = 0; hit = set()
gen = lambda x: re.sub(r"\.\d+\.", ".%d.", re.sub(r": \[.*", "", x or ""))
for r, f, iv in W.files():
    if r["split"]:
        continue
    files += 1
    for k, (a, b) in enumerate(iv):
        if b == N - 1:
            continue
        s = H.state(b + 1); why = violations(s, f); det = f["refused_by"][s["program"]][1] if SIDE2 & set(why) else ""; back = iv[k + 1][0] if k + 1 < len(iv) else None
        E[b + 1, f["arch"], "+".join(why), gen(det)].append((r["id"], r["random"], r["top"], back)); hit.add(r["id"])
out = []
for (i, a, why, det), X in sorted(E.items()):
    b = {x[3] for x in X}; out.append(dict(release=H.names[i], date=utc(H.date[i])[:10], architecture=a, reason=why, detail=det, files=len(X), random=sum(x[1] for x in X), top=sum(x[2] for x in X), accepted_again=sorted(H.names[x] for x in b if x is not None), never_again=sum(x[3] is None for x in X),
                                           days=round(min((t(x) - t(i)).total_seconds() for x in b if x is not None) / 86400, 1) if b - {None} else None, example=X[0][0]))
S = dict(files=files, files_that_lost_support=len(hit), events=len(out), releases=len({o["release"] for o in out}), by_side={k: sum((o["reason"] in SIDE2) == v for o in out) for k, v in (("needs", False), ("demands", True))},
         repaired={k: sum((o["reason"] in SIDE2) == v and bool(o["accepted_again"]) for o in out) for k, v in (("needs", False), ("demands", True))})
json.dump(dict(S, list=out), open(f"{ROOT}/results/losses.json", "w"), indent=1); print(S)
for o in out:
    print(o["release"], o["date"], o["architecture"], o["reason"], o["detail"][:70], "| files", o["files"], "| again", o["accepted_again"][:3], o["days"], "| never", o["never_again"], o["example"])
