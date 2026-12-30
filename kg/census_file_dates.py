#!/usr/bin/env python3
"""Census step 3: last-commit date of the sampled file, for repositories created before their file's floor. -> data/census_file_dates.json
Usage: census_file_dates.py --ids ids.json --sample data/census_sample.jsonl --out data/census_file_dates.json"""
import argparse, json, os, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
ap = argparse.ArgumentParser(); [ap.add_argument(x, required=True) for x in ("--ids", "--sample", "--out")]; a = ap.parse_args()
S = {r["id"]: r for r in map(json.loads, open(a.sample))}; out = json.load(open(a.out)) if os.path.exists(a.out) else {}


def one(i):
    f = S[i]["file"]; d = os.path.dirname(f); u = f"https://huggingface.co/api/models/{i}/tree/{S[i]['sha']}" + (f"/{urllib.parse.quote(d)}" if d else "") + "?expand=true"
    for k in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "gguf-census/1.0"}), timeout=60) as r:
                return i, next((x["lastCommit"]["date"] for x in json.load(r) if x["path"] == f), None)
        except Exception as e:
            time.sleep(10 * (k + 1))
    return i, None


with ThreadPoolExecutor(4) as ex:
    for i, d in ex.map(one, [i for i in json.load(open(a.ids)) if i not in out]):
        if d:
            out[i] = d
json.dump(out, open(a.out, "w"), indent=0, sort_keys=True); print(len(out))
