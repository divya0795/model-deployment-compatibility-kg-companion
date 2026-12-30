#!/usr/bin/env python3
"""Second reader, step 2: sample 3,000 repositories at random (seed 4102) and the 500 most downloaded from the frame, and fetch their config.json with its commit.
Usage: configs.py --frame FRAME.jsonl --configs DIR   -> data/transformers_sample.jsonl (outcome of every sampled repository), DIR/<n>/config.json for the eligible ones"""
import argparse, concurrent.futures as F, json, os, random, re, time, urllib.error, urllib.parse, urllib.request
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ap = argparse.ArgumentParser(); ap.add_argument("--frame", required=True); ap.add_argument("--configs", required=True); a = ap.parse_args()
R = {}
for l in open(a.frame): r = json.loads(l); R[r["id"]] = r
ids = sorted(R); rnd = set(random.Random(4102).sample(ids, 3000)); top = set(sorted(ids, key=lambda i: (-(R[i]["downloads"] or 0), i))[:500]); S = sorted(rnd | top)
print(len(ids), "in the frame;", len(S), "sampled;", len(rnd & top), "in both", flush=True)


def get(i):
    if R[i]["gated"]: return dict(outcome="gated")
    u = f"https://huggingface.co/{urllib.parse.quote(i)}/resolve/main/config.json"
    for k in range(8):
        try:
            r = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python-urllib"}), timeout=60); return dict(outcome="ok", sha=r.headers.get("X-Repo-Commit"), raw=r.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            if e.code == 404: return dict(outcome="deleted" if e.headers.get("X-Error-Code") == "RepoNotFound" else "no config.json")
            if e.code in (401, 403): return dict(outcome="deleted or private")
            time.sleep(60 if e.code == 429 else 5)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError): time.sleep(5)
    return dict(outcome="no answer")


def judge(x):
    if x["outcome"] != "ok": return x
    try: d = json.loads(x["raw"])
    except ValueError: return dict(x, outcome="not valid JSON")
    if not isinstance(d, dict) or not d.get("model_type"): return dict(x, outcome="no model_type")
    return dict(x, outcome="own code" if d.get("auto_map") else "eligible", model_type=d["model_type"], stamp=d.get("transformers_version"))


os.makedirs(a.configs, exist_ok=True); n = 0
with F.ThreadPoolExecutor(12) as ex, open(f"{ROOT}/data/transformers_sample.jsonl", "w") as f:
    for k, (i, x) in enumerate(zip(S, ex.map(lambda i: judge(get(i)), S))):
        raw = x.pop("raw", None); f.write(json.dumps(dict(n=k, id=i, random=i in rnd, top=i in top, createdAt=R[i]["createdAt"], downloads=R[i]["downloads"], **x)) + "\n")
        if x["outcome"] == "eligible": os.makedirs(f"{a.configs}/{k:04d}", exist_ok=True); open(f"{a.configs}/{k:04d}/config.json", "w").write(raw)
