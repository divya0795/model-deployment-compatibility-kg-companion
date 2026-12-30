#!/usr/bin/env python3
"""Study V: the shares of RQ4 checked by loading. A sample of the recent census files is loaded (true header and tensor table, a hole for the weights, up to the creation of all tensors) with the newest published program and with the release that was
six months old at the upload. Usage: census_check.py --work DIR [--jobs N]   (resumable) -> results/census_check.jsonl, results/census_check.json (--summary)"""
import argparse, datetime as D, hashlib, json, os, re, shutil, sys, threading
from concurrent.futures import ThreadPoolExecutor
import boundary_llama as B, boundary_six as S
from contract import file_needs, tensor_names, violations
H, ROOT = B.H, B.ROOT; sys.path.insert(0, f"{ROOT}/analysis"); LOCK = threading.Lock(); TAG = {}; OUT = f"{ROOT}/results/census_check.jsonl"
from census import sub, wilson


def shared(tag, work):
    """One copy of each program for all files."""
    with LOCK:
        l = TAG.setdefault(tag, threading.Lock())
    with l:
        return B.program(tag, work)


def summary():
    L = [json.loads(l) for l in open(OUT)]; o = {}
    for g in ("random", "top"):
        X = [r for r in L if r["group"] == g and r.get("runs")]; und = lambda r, x: r["split"] and x["outcome"] == "contract" and x["kind"] == "tensors" and "tensors" not in x["predicted"]
        old = [(r, r["runs"][1]) for r in X if len(r["runs"]) > 1]; old = [(r, x) for r, x in old if x["outcome"] not in ("program does not start", "timeout")]; dec = [(r, x) for r, x in old if not und(r, x)]
        new = [(r, r["runs"][0]) for r in X]; nd = [(r, x) for r, x in new if not und(r, x)]; fail = lambda x: x["outcome"] != "passed"
        o[g] = dict(drawn=sum(r["group"] == g for r in L), no_program=sum(r["group"] == g and len(r.get("runs", [])) < 2 for r in L), old_undecided=len(old) - len(dec), old_agreement=wilson(sum(fail(x) == bool(x["predicted"]) for _, x in dec), len(dec)), old_fails=wilson(sum(fail(x) for _, x in dec), len(dec)),
                    old_predicted=wilson(sum(bool(x["predicted"]) for _, x in dec), len(dec)), refused_but_loads=[r["repository"] for r, x in dec if x["predicted"] and not fail(x)], accepted_but_fails=[[r["repository"], x["release"], x["error"]] for r, x in dec if not x["predicted"] and fail(x)],
                    new_undecided=len(new) - len(nd), newest_loads=wilson(sum(not fail(x) for _, x in nd), len(nd)), newest_fails=[[r["repository"], x["error"]] for r, x in nd if fail(x)])
    json.dump(o, open(f"{ROOT}/results/census_check.json", "w"), indent=1); print(json.dumps(o, indent=0)[:6000])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work"); ap.add_argument("--jobs", type=int, default=9); ap.add_argument("--summary", action="store_true"); a = ap.parse_args()
    if a.summary:
        return summary()
    done = {(r["group"], r["repository"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set(); nm = tensor_names(); sha = {r["id"]: r["sha"] for r in map(json.loads, open(f"{ROOT}/data/census_sample.jsonl"))}
    HD = {r["id"]: r for r in map(json.loads, open(f"{ROOT}/data/census_headers.jsonl"))}; C = json.load(open(f"{ROOT}/data/census_recent_needs.json")); newest = S.near(len(H.rel) - 1, -1); os.makedirs(a.work, exist_ok=True)
    J = [(g, r) for g, n in (("random", 200), ("top", 100)) for r in sorted((r for r in C if r[g]), key=lambda r: hashlib.sha256(("V:" + r["id"]).encode()).hexdigest())[:n] if (g, r["id"]) not in done]

    def do(j):
        g, c = j; r = HD[c["id"]]; f = file_needs(r, B.TY.get(r["id"]), B.KNOWN, nm)[0]; w = f"{a.work}/{g}-{hashlib.sha256(r['id'].encode()).hexdigest()[:10]}"; os.makedirs(w, exist_ok=True)
        i = H.at_date(f"{sub(D.date.fromisoformat(c['up']), 6)}T23:59:59+00:00"); k = S.near(i, -1); k = S.near(i, 1) if k is None else k
        o = dict(group=g, repository=r["id"], file=r["file"], uploaded=c["up"], split=bool(re.search(r"-of-\d{5}", r["file"])), six_months_older=H.names[i], runs=[])
        try:
            p = B.prepare(dict(id=r["id"], file=r["file"], sha=sha.get(r["id"]) or "main"), f, w)
            for q in (newest, k):
                if q is not None:
                    o["runs"].append(dict(release=H.names[q], predicted=violations(H.state(q), f), **S.load(S.exe_of(shared(H.names[q], a.work)), p)))
        except Exception as e:
            o["skipped"] = f"{type(e).__name__}: {e}"[:200]
        shutil.rmtree(w, ignore_errors=True)
        with LOCK, open(OUT, "a") as z:
            z.write(json.dumps(o).replace(os.path.expanduser("~"), "/Users/USER") + "\n")
        print(g, r["id"], o.get("skipped") or [(x["release"], x["outcome"], x["predicted"]) for x in o["runs"]], flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(do, J))
    summary()


if __name__ == "__main__":
    main()
