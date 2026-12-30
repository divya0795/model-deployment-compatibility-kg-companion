#!/usr/bin/env python3
"""Study P: releases published after the study's last one. The extractors and the interpreter, unchanged since the commit that fixes the predictions of W and X, are run on the later history (kg/contract_history.py, tensor_history.py and loader_source.py with --history),
and files are judged and loaded with the newest published release. The files: (a) 100 recently created GGUF repositories of the Hub that are not in the census, in the order of the SHA-256 of "P:" and the repository name; one file of each, by hash, also judged and loaded with the release that was six months old on 2026-12-29 (the last published one before 2026-06-29); (b) every census file whose verdict differs between the study's last release and the newest one.
Usage: later_releases.py --history DIR --repositories FILE --work DIR --plan      writes data/later_releases_plan.jsonl (no load)
       later_releases.py --work DIR                                             loads -> results/later_releases.jsonl"""
import argparse, gzip, hashlib, json, os, re, shutil, sys, threading
from concurrent.futures import ThreadPoolExecutor
import boundary_llama as B, boundary_six as S
import demands as D, loader_interp as L
from contract import DEMANDS, History, violations
ROOT = B.ROOT; LOCK = threading.Lock(); PLAN, OUT = f"{ROOT}/data/later_releases_plan.jsonl", f"{ROOT}/results/later_releases.jsonl"; sha = lambda r: r.get("sha") or "main"


def verdict(H, PR, r, i):
    """Reasons why release i refuses the file (header r), and the demand's detail."""
    f = D.needs(r); s = H.state(i); v = violations(s, f)
    if v:
        return v, None
    o = L.refusal(PR.program(s["program"], f["arch"]), L.Header(r)); return ([DEMANDS[o[0]]], o[1]) if o else ([], None)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--history"); ap.add_argument("--repositories"); ap.add_argument("--work"); ap.add_argument("--jobs", type=int, default=8); ap.add_argument("--plan", action="store_true"); a = ap.parse_args(); P = {r[0]: r for r in map(json.loads, open(f"{ROOT}/data/llama_programs.jsonl"))}
    if a.plan:
        N, PN = History(f"{a.history}/contract_history.json", programs=True), L.Programs(f"{a.history}/loader_source.json.gz"); O, PO = History(programs=True), L.Programs(); new = max(i for i, n in enumerate(N.names) if n in P); old = len(O.rel) - 1; half = max(i for i in range(O.at_date("2026-06-28T23:59:59+00:00") + 1) if O.names[i] in P); out = []
        for r in map(json.loads, open(a.repositories)):
            if "tensors" in r:
                v, d = verdict(N, PN, r, new); out.append(dict(group="new repositories", repository=r["id"], file=r["file"], sha=r.get("sha"), architecture=D.needs(r)["arch"], split=bool(re.search(r"-of-\d{5}", r["file"])), release=N.names[new], predicted=v, detail=d, at_the_last_release_of_the_study=verdict(O, PO, r, old)[0])); v, d = verdict(O, PO, r, half); out.append(dict(out[-1], group="new repositories, six months older release", release=O.names[half], predicted=v, detail=d))
        S_ = {r["id"]: r.get("sha") for r in map(json.loads, open(f"{ROOT}/data/census_sample.jsonl"))}
        for r in map(json.loads, gzip.open(f"{ROOT}/data/headers.jsonl.gz", "rt")):
            if "tensors" not in r or r["id"] not in S_:
                continue
            (v, d), (w, _) = verdict(N, PN, r, new), verdict(O, PO, r, old)
            if bool(v) != bool(w):
                out.append(dict(group="census, verdict changed", repository=r["id"], file=r["file"], sha=S_[r["id"]], architecture=D.needs(r)["arch"], split=bool(re.search(r"-of-\d{5}", r["file"])), release=N.names[new], predicted=v, detail=d, at_the_last_release_of_the_study=w))
        with open(PLAN, "w") as g:
            g.writelines(json.dumps(x) + "\n" for x in out)
        print("releases after the study:", len(N.names) - len(O.names), "newest with a program:", N.names[new], N.date[new], "| changes of the contract:", sum(b > old for b, _, _ in N.runs), "| files:", len(out), "refused:", sum(bool(x["predicted"]) for x in out)); return
    done = {(r["repository"], r["release"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set(); T = [x for x in map(json.loads, open(PLAN)) if (x["repository"], x["release"]) not in done]; os.makedirs(a.work, exist_ok=True); exe = {t: S.exe_of(B.program(t, a.work)) for t in {x["release"] for x in T}}

    def one(x):
        w = f"{a.work}/p-{hashlib.sha256((x['repository'] + x['release']).encode()).hexdigest()[:12]}"; os.makedirs(w, exist_ok=True); r = dict(x)
        try:
            r["run"] = S.load(exe[x["release"]], B.prepare(dict(id=x["repository"], file=x["file"], sha=sha(x)), None, w))
        except Exception as e:
            r["skipped"] = f"{type(e).__name__}: {e}"[:200]
        shutil.rmtree(w, ignore_errors=True)
        with LOCK, open(OUT, "a") as g:
            g.write(json.dumps(r).replace(os.path.expanduser("~"), "/Users/USER") + "\n")
        print(x["group"], x["release"], x["repository"], x["predicted"], r.get("skipped") or r["run"]["outcome"], "" if "skipped" in r or bool(x["predicted"]) == (r["run"]["outcome"] != "passed") else "<<< " + str(r["run"]["error"])[-160:], flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(one, T))


if __name__ == "__main__":
    main()
