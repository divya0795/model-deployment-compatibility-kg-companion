#!/usr/bin/env python3
"""Sixth need: the names of the tensors in every census file and every GGUF file of the execution study, read from the tensor table (no weights). Layer and expert numbers are replaced by %d, so a file has
a few dozen names. Usage: tensor_names.py [--jobs N]   (resumable) -> data/tensor_names.jsonl: {id, file, names: index into the pool} and data/tensor_name_sets.json: the pool of distinct sets"""
import argparse, json, os, re, struct, sys, urllib.parse
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/kg")
from census_headers import parse
from census_types import STEP, block, table


def names(b, p, n):
    s = set()
    for _ in range(n):
        k = struct.unpack_from("<Q", b, p)[0]; s.add(re.sub(r"(?<=\.)\d+(?=\.)", "%d", b[p + 8:p + 8 + k].decode("utf8", "replace"))); p += 8 + k
        p += 4 + 8 * struct.unpack_from("<I", b, p)[0] + 12
    return sorted(s)


def one(r):
    u = f"https://huggingface.co/{r['id']}/resolve/{r['sha'] or 'main'}/{urllib.parse.quote(r['file'])}"; b = b""; o = dict(id=r["id"], file=r["file"])
    try:
        while len(b) < 160 << 20:
            x = block(u, len(b)); b += x; h = parse(b, True); t = table(b, h["end"], h["n_tensors"]) if h.get("complete") else None
            if t is not None:
                return dict(o, names=names(b, h["end"], h["n_tensors"]), types=t, version=h["version"], kv=h["kv"])
            if "error" in h or len(x) < STEP:
                break
        return dict(o, error="tensor table not reached")
    except Exception as e:
        return dict(o, error=f"{type(e).__name__}: {e}"[:100])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=16); a = ap.parse_args(); out, pool = f"{ROOT}/data/tensor_names.jsonl", f"{ROOT}/data/tensor_name_sets.json"
    P = json.load(open(pool)) if os.path.exists(pool) else []; I = {tuple(p): i for i, p in enumerate(P)}
    seen = {(r["id"], r["file"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set(); S = {r["id"]: r for r in map(json.loads, open(f"{ROOT}/data/census_sample.jsonl"))}
    R = [dict(id=r["id"], sha=S[r["id"]].get("sha"), file=r["file"]) for r in map(json.loads, open(f"{ROOT}/data/census_types.jsonl")) if "types" in r]
    R += [dict(id=r["repo"], sha=r["sha"], file=r["files"][0]) for r in map(json.loads, open(f"{ROOT}/data/artifacts.jsonl")) if r["format"] == "gguf"]
    with open(out, "a") as f, ThreadPoolExecutor(a.jobs) as ex:
        for x in ex.map(one, [r for r in R if (r["id"], r["file"]) not in seen]):
            x = {k: v for k, v in x.items() if k in ("id", "file", "names", "error")}
            if "names" in x:
                k = tuple(x["names"]); x["names"] = I.setdefault(k, len(I))
                if x["names"] == len(P):
                    P.append(list(k)); json.dump(P, open(pool, "w"), separators=(",", ":"))
            f.write(json.dumps(x) + "\n"); f.flush()
    print("done", len(R), "files,", len(P), "distinct sets")


if __name__ == "__main__":
    main()
