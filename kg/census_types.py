#!/usr/bin/env python3
"""Census step 3: the complete header and tensor table of every sampled file (all tensor types with their counts), read in blocks up to the end of the table. No weights are read beyond the last
block. Usage: census_types.py --out data/census_types.jsonl [--jobs N]   (resumable; one line per file)"""
import argparse, collections, json, os, struct, sys, time, urllib.error, urllib.parse, urllib.request
from concurrent.futures import ProcessPoolExecutor
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/kg")
from census_headers import parse
STEP = 8 << 20


def block(u, a):
    for i in range(7):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "gguf-census/1.0", "Range": f"bytes={a}-{a + STEP - 1}"}), timeout=90) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 416:
                return b""
            if e.code in (401, 403, 404, 451):
                raise
            time.sleep(8 * (i + 1))
        except OSError:
            time.sleep(4 * (i + 1))
    raise RuntimeError("retries exhausted")


def table(b, p, n):
    c = collections.Counter()
    for _ in range(n):
        if p + 8 > len(b):
            return None
        p += 8 + struct.unpack_from("<Q", b, p)[0]
        if p + 4 > len(b):
            return None
        d = struct.unpack_from("<I", b, p)[0]; p += 4 + 8 * d
        if p + 12 > len(b):
            return None
        c[struct.unpack_from("<I", b, p)[0]] += 1; p += 12
    return c


def one(r):
    u = f"https://huggingface.co/{r['id']}/resolve/{r['sha'] or 'main'}/{urllib.parse.quote(r['file'])}"; b = b""; o = dict(id=r["id"], file=r["file"])
    try:
        while len(b) < 160 << 20:
            x = block(u, len(b)); b += x
            if b[4:8] == b"\1\0\0\0":
                return dict(o, error="GGUF version 1")
            h = parse(b, True)
            if "error" in h:
                return dict(o, error=h["error"])
            t = table(b, h["end"], h["n_tensors"]) if h["complete"] else None
            if t is not None:
                return dict(o, version=h["version"], types=t, kv={k: v for k, v in h["kv"].items() if k in ("general.architecture", "general.file_type", "tokenizer.ggml.model", "tokenizer.ggml.pre") or k.endswith(".expert_count")}, bytes_read=len(b))
            if len(x) < STEP:
                return dict(o, error="file ends before its tensor table")
        return dict(o, error="tensor table not reached in 160 MB")
    except Exception as e:
        return dict(o, error=f"{type(e).__name__}: {e}"[:100])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--jobs", type=int, default=8); a = ap.parse_args()
    ok = {r["id"] for r in map(json.loads, open(f"{ROOT}/data/census_headers.jsonl")) if not r.get("error")}
    seen = {json.loads(l)["id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    R = [r for r in map(json.loads, open(f"{ROOT}/data/census_sample.jsonl")) if r["id"] in ok and r["id"] not in seen]; t = time.time()
    with open(a.out, "a") as f, ProcessPoolExecutor(a.jobs) as ex:
        for i, x in enumerate(ex.map(one, R)):
            f.write(json.dumps(x) + "\n"); f.flush()
            if i % 200 == 199:
                print(i + 1, "of", len(R), int(time.time() - t), "s", flush=True)
    print("done", len(R), int(time.time() - t), "s")


if __name__ == "__main__":
    main()
