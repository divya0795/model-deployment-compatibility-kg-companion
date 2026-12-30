#!/usr/bin/env python3
"""Census, check of a sixth need: files of the architecture llama that carry the tensor rope_freqs.weight although their floor is older than b3472, the first release that creates it.
Older releases accept all five kinds and stop with "wrong number of tensors". Usage: census_rope_freqs.py [--jobs N]   (resumable) -> data/census_rope_freqs.jsonl, results/rope_freqs.json"""
import argparse, csv, json, os, sys, urllib.parse
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/kg")
from census_headers import parse
from census_types import STEP, block, table
FIRST = 3472


def one(r):
    u = f"https://huggingface.co/{r['id']}/resolve/{r['sha'] or 'main'}/{urllib.parse.quote(r['file'])}"; b = b""
    try:
        while len(b) < 160 << 20:
            x = block(u, len(b)); b += x; h = parse(b, True)
            if h.get("complete") and table(b, h["end"], h["n_tensors"]) is not None:
                return dict(id=r["id"], file=r["file"], rope_freqs=b.find(b"\x11\0\0\0\0\0\0\0rope_freqs.weight", h["end"]) >= 0)
            if len(x) < STEP:
                break
        return dict(id=r["id"], file=r["file"], error="tensor table not reached")
    except Exception as e:
        return dict(id=r["id"], file=r["file"], error=f"{type(e).__name__}: {e}"[:100])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=16); a = ap.parse_args(); out = f"{ROOT}/data/census_rope_freqs.jsonl"
    C = [x for x in csv.DictReader(open(f"{ROOT}/data/census_floors.csv")) if x["status"] == "open"]; want = {x["repository"] for x in C if x["architecture"] == "llama" and int(x["floor"][1:]) < FIRST and x["uploaded"] >= "2024-07-01"}
    seen = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set(); S = {r["id"]: r for r in map(json.loads, open(f"{ROOT}/data/census_sample.jsonl"))}; H = {r["id"]: r["file"] for r in map(json.loads, open(f"{ROOT}/data/census_headers.jsonl"))}
    with open(out, "a") as f, ThreadPoolExecutor(a.jobs) as ex:
        for x in ex.map(one, [dict(id=i, sha=S[i].get("sha"), file=H[i]) for i in sorted(want - seen)]):
            f.write(json.dumps(x) + "\n"); f.flush()
    R = {r["id"]: r for r in map(json.loads, open(out))}; o = {}
    for g in ("random", "top"):
        X = [x for x in C if x[g] == "1"]; Y = [x for x in X if x["repository"] in want]
        o[g] = dict(open_files=len(X), checked=len(Y), unread=sum("error" in R[x["repository"]] for x in Y), floor_too_early=sum(R[x["repository"]].get("rope_freqs", False) for x in Y), recent=sum(R[x["repository"]].get("rope_freqs", False) and x["uploaded"] >= "2025-12-28" for x in Y))
    json.dump(o, open(f"{ROOT}/results/rope_freqs.json", "w"), indent=1); print(o)


if __name__ == "__main__":
    main()
