#!/usr/bin/env python3
"""Follow-up to E2: loads the published .tflite files whose declared minimum is lower than the inferred floor, in the released interpreter of each of the two versions.
Usage: tflite_load_files.py --wheels DIR --py39 PYTHON --py312 PYTHON --work DIR   -> results/tflite_declared_too_low.json      (one file on disk at a time per worker)"""
import argparse, glob, hashlib, json, os, subprocess, sys, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
ONE = """
import sys; sys.path.insert(0, sys.argv[3])
from tflite_probe import load
f = load(sys.argv[1]).CreateWrapperFromFile
for a in ((sys.argv[2], 1, [], [], False), (sys.argv[2], 1, [], [], False, False), (sys.argv[2], 1, [], [], False, False, False), (sys.argv[2], 1, [], [], False, False, False, False)):
    try:
        f(*a); print("LOADED"); break
    except TypeError:
        continue
    except Exception as e:
        print("ERROR", str(e).replace(chr(10), " ")[:200]); break
"""


def main():
    ap = argparse.ArgumentParser(); [ap.add_argument(x, required=True) for x in ("--wheels", "--py39", "--py312", "--work")]; a = ap.parse_args(); os.makedirs(a.work, exist_ok=True)
    raw = {r["id"]: r for r in map(json.loads, open(f"{ROOT}/data/tflite_files.jsonl"))}
    X = [r for r in json.load(open(f"{ROOT}/results/tflite_files.json"))["rows"] if r["outcome"] == "declared too low" and tuple(map(int, r["declared"].split(".")[:2])) >= (2, 5)]

    def one(r):
        q = raw[r["id"]]; o = dict(id=r["id"], file=r["file"], size=q["size"], declared=r["declared"], floor=r["floor"], set_by=r["set_by"])
        if q["size"] >= 350e6:
            return dict(o, skipped="350 MB or larger")
        p = f"{a.work}/{hashlib.sha256(r['id'].encode()).hexdigest()[:12]}.tflite"
        try:
            urllib.request.urlretrieve(f"https://huggingface.co/{r['id']}/resolve/{q['sha']}/{urllib.parse.quote(r['file'])}", p); o["runs"] = {}
            for v in (r["declared"], r["floor"]):
                d = glob.glob(f"{a.wheels}/{'.'.join(v.split('.')[:2])}.*")[0]; py = a.py312 if d.endswith("cp312") else a.py39
                t = subprocess.run([py, "-c", ONE, d, p, HERE], capture_output=True, text=True, timeout=300); o["runs"][os.path.basename(d).split("-")[0]] = ([l for l in t.stdout.split("\n") if l.startswith(("LOADED", "ERROR"))] or [t.stderr[-200:]])[0]
        finally:
            if os.path.exists(p):
                os.remove(p)
        return o
    with ThreadPoolExecutor(4) as ex:
        out = list(ex.map(one, X))
    json.dump(out, open(f"{ROOT}/results/tflite_declared_too_low.json", "w"), indent=1); [print(o["declared"], o["floor"], o.get("skipped") or o["runs"], o["id"]) for o in out]


if __name__ == "__main__":
    main()
