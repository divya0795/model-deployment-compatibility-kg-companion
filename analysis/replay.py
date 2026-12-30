#!/usr/bin/env python3
"""RQ1: the regression check as a developer could have run it. At each llama.cpp release only the headers of repositories that existed on that day are used; an alarm is a release that refuses a file its predecessor accepted.
-> results/replay.json"""
import collections, datetime as D, json, os, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path[:0] = [f"{ROOT}/kg", f"{ROOT}/exec"]
from contract import DEMANDS, utc, violations
import two_sided as W
H = W.H; N = W.N; t = lambda s: D.datetime.fromisoformat(utc(s)); born = {r["id"]: t(r["createdAt"].replace("Z", "+00:00")) for r in map(json.loads, open(f"{ROOT}/data/census_sample.jsonl"))}
E = collections.defaultdict(list); files = 0; births = []
for r, f, iv in W.files():
    if r["split"]: continue
    files += 1; births.append(born[r["id"]])
    for k, (a, b) in enumerate(iv):
        if b == N - 1: continue
        back = iv[k + 1][0] if k + 1 < len(iv) else None; s = H.state(b + 1)
        E[b + 1].append(dict(id=r["id"], arch=f["arch"], why="+".join(violations(s, f)), existed=born[r["id"]] <= t(H.date[b + 1]), back=back and H.names[back], days=back and round((t(H.date[back]) - t(H.date[b + 1])).total_seconds() / 86400, 1)))
out = []
for i, X in sorted(E.items()):
    Y = [x for x in X if x["existed"]]
    out.append(dict(release=H.names[i], date=utc(H.date[i])[:10], headers_available=sum(b <= t(H.date[i]) for b in births), refused_in_census=len(X), refused_existing=len(Y), architectures=sorted({x["arch"] for x in Y}), why=dict(collections.Counter(x["why"] for x in Y)),
                    examples=[(x["id"], x["arch"], x["why"], x["back"], x["days"]) for x in Y[:4]]))
S = dict(files=files, files_refused=len({x["id"] for X in E.values() for x in X}), files_refused_that_existed=len({x["id"] for X in E.values() for x in X if x["existed"]}), releases_with_losses=len(out), alarms=sum(o["refused_existing"] > 0 for o in out), list=out)
json.dump(S, open(f"{ROOT}/results/replay.json", "w"), indent=1); print({k: v for k, v in S.items() if k != "list"})
for o in out: print(o["release"], o["date"], "headers", o["headers_available"], "| census", o["refused_in_census"], "| existing", o["refused_existing"], o["architectures"], o["why"], o["examples"][:1])
