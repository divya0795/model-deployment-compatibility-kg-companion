#!/usr/bin/env python3
"""llama.cpp README's supported-model list over time (baseline of the field-log study), with the frozen extractor's reader.
Usage: readme_history.py --llama-repo PATH --out data/readme_models.json"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collect_engines import readme_models
from contract_history import git
ap = argparse.ArgumentParser(); ap.add_argument("--llama-repo", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
R = a.llama_repo
pos = {c: i for i, c in enumerate(git(R, "log", "--reverse", "--first-parent", "--format=%H", "b1046~1..b13719").decode().split())}
cs = git(R, "log", "--reverse", "--first-parent", "--format=%H", "b1046~1..b13719", "--", "README.md").decode().split()
first = next(iter(pos)); cs = [first] + [c for c in cs if c != first]
b = [git(R, "ls-tree", c, "--", "README.md").decode().split()[2] for c in cs]
inp = ("\n".join(sorted(set(b))) + "\n").encode()
git(R, "-c", "fetch.negotiationAlgorithm=noop", "fetch", "-q", "origin", "--no-tags", "--no-write-fetch-head", "--filter=blob:none", "--stdin", inp=inp)
out, last = [], None
for c, o in zip(cs, b):
    m = readme_models(git(R, "cat-file", "blob", o).decode("utf8", "replace"))
    if m != last:
        out.append([pos[c], c[:12], m]); last = m
json.dump(out, open(a.out, "w")); print(len(cs), "README versions,", len(out), "lists")
