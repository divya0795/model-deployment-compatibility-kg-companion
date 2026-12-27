#!/usr/bin/env python3
"""Architecture ablation (study_design.md lists it among the source-tree ablations; run late, on
2026-12-25, after the review pointed out it was missing). The frozen kg/build_kg.py is not changed:
this script loads its engine facts, replaces each release's architecture facts (llama.cpp graph
builders, mlx-lm model files) by every architecture any release or artifact names, as the other
ablations do for their kind, and then runs the frozen evaluator.

Usage: PYTHONHASHSEED=0 ablate_arch.py --data DATA --params PARAMS --out preds/kg-no-arch.jsonl
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kg"))
import build_kg as K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--params", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    afs = K.load_jsonl(f"{a.data}/artifact_facts.jsonl")
    names = set()
    for x in afs:
        f = x.get("facts") or {}
        if "kv" in f and f["kv"].get("general.architecture"):
            names.add(f["kv"]["general.architecture"])
        if "config" in f and f["config"].get("model_type"):
            names.add(f["config"]["model_type"])
    load = K.load_jsonl

    def patched(path):
        rows = load(path)
        if path.endswith("engine_facts.jsonl"):
            built = names | {x for e in rows if e["engine"] == "llama.cpp" for x in e["facts"]["arch_built"]}
            mt = names | {x for e in rows if e["engine"] != "llama.cpp" for x in e["facts"]["model_type"]}
            for e in rows:
                if e["engine"] == "llama.cpp":
                    e["facts"]["arch_built"] = sorted(built)
                else:
                    e["facts"]["model_type"] = sorted(mt)
        return rows

    K.load_jsonl = patched
    recs, db, stats = K.run_kg(a.data, K.load_params(a.params), [], None, "kg-no-arch")
    with open(a.out, "w") as out:
        for r in recs:
            out.write(json.dumps(r, default=str) + "\n")
    print(json.dumps(stats), file=sys.stderr)


if __name__ == "__main__":
    main()
