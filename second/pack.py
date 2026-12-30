#!/usr/bin/env python3
"""Pack the per-release results of history.py and the configuration files. Usage: pack.py --hist DIR --configs DIR  -> data/transformers_history.json.gz, data/transformers_configs.jsonl.gz"""
import argparse, gzip, json, os, re
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); ap = argparse.ArgumentParser(); [ap.add_argument("--" + x, required=True) for x in ("hist", "configs")]; ap.add_argument("--name", default="transformers_history"); a = ap.parse_args()
R = json.load(open(f"{a.hist}/_releases.json")); ix, out, V = {}, [], {}
for r in R:
    d = json.load(open(f"{a.hist}/{r['version']}.json")); r["stated"], r["env"] = d["stated"], d["env"]
    for f, x in sorted(d["results"].items()):
        x = [str(y).replace(a.configs, "").replace(os.path.realpath(a.configs), "") for y in x]; x = [re.sub(r"/\S*?/(?:site-packages|hubs/[^/]+)/", "", y) for y in x]; k = json.dumps(x)
        if k not in ix: ix[k] = len(out); out.append(x)
        V.setdefault(f, []).append(ix[k])
assert {len(v) for v in V.values()} == {len(R)}
gz = lambda p: gzip.GzipFile(p, "wb", mtime=0)
with gz(f"{ROOT}/data/{a.name}.json.gz") as f: f.write(json.dumps(dict(releases=R, outcomes=out, verdicts=V)).encode())
with gz(f"{ROOT}/data/transformers_configs.jsonl.gz") as f:
    for d in sorted(os.listdir(a.configs)): f.write((json.dumps(dict(n=d, config=open(f"{a.configs}/{d}/config.json").read())) + "\n").encode())
print(len(R), "releases,", len(V), "files,", len(out), "distinct outcomes")
