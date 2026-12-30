#!/usr/bin/env python3
"""What a loader can see of a GGUF file before it reads weights: every metadata entry with its type (numeric arrays up to 1,024 entries with their values, others with their length) and the complete tensor table
(name, dimensions, type), for every census file and every GGUF file of the execution study. No weights are downloaded. Other lists of files (JSON lines with id, sha, file) can be given.
Usage: full_headers.py --out FILE [--list FILE] [--jobs N]   (resumable) -> one JSON object per line: {id, file, version, kv: {key: [type, value]}, tensors: [[name, dims, type], ...]}"""
import argparse, json, os, struct, sys, threading, time, urllib.parse
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/kg")
from census_headers import FM, SC
from census_types import STEP, block


def header(b):
    """The header as a dict, or None if b is too short."""
    if b[:4] != b"GGUF":
        return dict(error="not GGUF")
    ver = struct.unpack_from("<I", b, 4)[0]
    if ver > 1000:
        return dict(error="big-endian")
    L = "I" if ver == 1 else "Q"; w = struct.calcsize("<" + L); u = lambda f, p: struct.unpack_from("<" + f, b, p)[0]
    try:
        nt, nk, p, kv, T = u(L, 8), u(L, 8 + w), 8 + 2 * w, {}, []

        def st(p):
            n = u(L, p); e = p + w + n
            if e > len(b):
                raise struct.error
            return b[p + w:e].decode("utf8", "replace"), e
        for _ in range(nk):
            k, p = st(p); t = u("I", p); p += 4
            if t == 8:
                v, p = st(p); kv[k] = [8, v[:300]]
            elif t == 9:
                it, n = u("I", p), u(L, p + 4); p += 4 + w; v = None
                if it == 8:
                    fb = int.from_bytes; size = len(b)
                    for _ in range(n):
                        p += w + fb(b[p:p + w], "little")
                        if p > size:
                            raise struct.error
                elif it in SC:
                    if n <= 1024:
                        v = list(struct.unpack_from(f"<{n}{FM[it]}", b, p))
                    p += n * SC[it]
                else:
                    return dict(error=f"array of {it}")
                kv[k] = [9, it, n, v]
            elif t in FM:
                kv[k] = [t, u(FM[t], p)]; p += struct.calcsize("<" + FM[t])
            else:
                return dict(error=f"value type {t}")
        for _ in range(nt):
            k, p = st(p); d = u("I", p); T.append([k, list(struct.unpack_from(f"<{d}{L}", b, p + 4)), u("I", p + 4 + d * w)]); p += 4 + d * w + 12
        return dict(version=ver, kv=kv, tensors=T)
    except struct.error:
        return None


def one(r):
    u = f"https://huggingface.co/{r['id']}/resolve/{r.get('sha') or 'main'}/{urllib.parse.quote(r['file'])}"; b = b""; o = dict(id=r["id"], file=r["file"])
    try:
        while len(b) < 160 << 20:
            x = block(u, len(b)); b += x; h = header(b)
            if h:
                return dict(o, **h)
            if len(x) < STEP:
                break
        return dict(o, error="tensor table not reached")
    except Exception as e:
        return dict(o, error=f"{type(e).__name__}: {e}"[:100])


def files():
    S = {r["id"]: r.get("sha") for r in map(json.loads, open(f"{ROOT}/data/census_sample.jsonl"))}
    return [dict(id=r["id"], sha=S[r["id"]], file=r["file"]) for r in map(json.loads, open(f"{ROOT}/data/census_types.jsonl")) if "types" in r] + \
           [dict(id=r["repo"], sha=r["sha"], file=r["files"][0]) for r in map(json.loads, open(f"{ROOT}/data/artifacts.jsonl")) if r["format"] == "gguf" and r["files"]]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--list"); ap.add_argument("--jobs", type=int, default=24); a = ap.parse_args(); t0 = time.time()
    seen = {(r["id"], r["file"]) for r in map(json.loads, open(a.out)) if "error" not in r} if os.path.exists(a.out) else set(); R = [json.loads(l) for l in open(a.list)] if a.list else files()
    R = [r for r in {(r["id"], r["file"]): r for r in R}.values() if (r["id"], r["file"]) not in seen]; n = 0; lock = threading.Lock()

    def do(r):
        nonlocal n
        x = json.dumps(one(r))
        with lock:
            f.write(x + "\n"); n += 1
            if n % 200 == 0:
                f.flush(); print(n, "of", len(R), int(time.time() - t0), "s", flush=True)
    with open(a.out, "a") as f, ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(do, R))
    print("done", len(R), int(time.time() - t0), "s")


if __name__ == "__main__":
    main()
