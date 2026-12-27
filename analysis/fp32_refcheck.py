#!/usr/bin/env python3
"""Evaluate the fp32 reference check (external review R2, Q5) against its pre-set criterion and run
the sensitivity it calls for. Changes no frozen label or prediction; reads them after the freeze
check.

Criterion (fixed before the Studio job ran, revision_letter.md R2-Q5): a reference perplexity passes
when |engine reference - fp32| / fp32 <= 2%, per model and engine family, each engine compared with
the fp32 computation under its own tokenisation (exec/ref_check_transformers.py: llama_protocol for
llama.cpp, mlx_protocol for mlx-lm). Engine references come from results/references.csv.

For every (base, engine) that misses, its test queries are relabelled with the fp32 reference in
place of the engine reference (exec/label.py: Degraded when ppl / ref > 1 + delta; Fails, OOM and
non-finite perplexities are unchanged), and every method is rescored: macro-F1, Degraded F1, the KG
cluster-bootstrap CI and the paired KG - learned difference.

Usage: fp32_refcheck.py --labels LABELS --preds PREDS --learned-facts results/learned_facts_preds.jsonl.gz
                        --companion COMP --out results/fp32_refcheck.json
"""
import argparse, csv, glob, gzip, json, math, os, sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kg"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "exec"))
import freeze
from evaluate import macro_f1, boot
from supplementary import load_preds, per_class_f1
from review_r3 import paired

TOL, DELTA = 0.02, 0.10
PROTO = {"llama.cpp": ("llama_protocol", "llama_ppl"), "mlx-lm": ("mlx_protocol", "mlx_ppl")}


def score(labs, P):
    out = {}
    for m, pm in sorted(P.items()):
        if m.startswith("llm_"):
            continue
        pairs = [(labs[q]["label"], pm[q]["verdict"]) for q in labs if q in pm]
        out[m] = dict(n=len(pairs), macro_f1=macro_f1(pairs), f1_DEGRADED=per_class_f1(pairs)["DEGRADED"])
    out["kg"]["ci"] = boot([dict(labs[q], pred=P["kg"][q]["verdict"]) for q in labs if q in P["kg"]])
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("labels", "preds", "learned_facts", "companion", "out"):
        ap.add_argument("--" + k.replace("_", "-"), required=True)
    a = ap.parse_args()
    res = dict(frozen_commit=freeze.check(), tolerance=TOL, delta=DELTA, checks=[])
    refs = {r["base"]: r for r in csv.DictReader(open(f"{a.companion}/results/references.csv"))}
    miss = {}
    for p in sorted(glob.glob(f"{a.companion}/results/refcheck/*.json")):
        fp = json.load(open(p))
        if "repo" not in fp:
            continue  # revisions.json, not a per-model result
        for eng, (proto, col) in PROTO.items():
            e = refs[fp["repo"]][col]
            if e == "":
                continue
            f32 = fp[proto]["ppl"]
            dev = (float(e) - f32) / f32
            ok = abs(dev) <= TOL
            res["checks"].append(dict(base=fp["repo"], engine=eng, engine_ref=float(e), fp32=f32,
                                      rel_dev=dev, passes=ok, slot=refs[fp["repo"]][col.split("_")[0] + "_slot"],
                                      quant=refs[fp["repo"]][col.split("_")[0] + "_quant"]))
            if not ok:
                miss[(fp["repo"], eng)] = f32

    labs = {x["query"]: x for x in map(json.loads, open(f"{a.labels}/labels_test.jsonl"))}
    P = load_preds(a.preds)
    for r in map(json.loads, gzip.open(a.learned_facts, "rt")):
        P[r["method"]][r["query"]] = r
    res["original"] = score(labs, P)

    new, changed = {}, {}
    for q, x in labs.items():
        y = dict(x)
        f32 = miss.get((x["base"], x["engine"]))
        if f32 and x["label"] in ("RUNS", "DEGRADED") and x["ppl"] is not None and math.isfinite(x["ppl"]):
            y["label"] = "DEGRADED" if x["ppl"] / f32 > 1 + DELTA else "RUNS"
            y["ratio"] = x["ppl"] / f32
            if y["label"] != x["label"]:
                k = f"{x['label']}->{y['label']}"
                changed[k] = changed.get(k, 0) + 1
        new[q] = y
    res["affected_queries"] = sum(1 for x in labs.values() if (x["base"], x["engine"]) in miss)
    res["label_changes"] = changed
    res["relabelled"] = score(new, P)
    res["paired_kg_minus_learned"] = dict(
        original=paired(labs, [q for q in labs if q in P["learned"]], P["kg"], P["learned"]),
        relabelled=paired(new, [q for q in new if q in P["learned"]], P["kg"], P["learned"]))
    for k in ("original", "relabelled"):
        res[k + "_ranking"] = [m for m, _ in sorted(res[k].items(), key=lambda kv: -kv[1]["macro_f1"])]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    for c in res["checks"]:
        print(f"{c['base']:34s} {c['engine']:9s} {c['slot']}/{c['quant']:14s} eng={c['engine_ref']:.4f} "
              f"fp32={c['fp32']:.4f} dev={100 * c['rel_dev']:+.2f}% {'pass' if c['passes'] else 'MISS'}")
    print("affected", res["affected_queries"], "changes", changed)
    for m in res["original"]:
        o, n = res["original"][m], res["relabelled"][m]
        print(f"{m:22s} F1 {o['macro_f1']:.4f}->{n['macro_f1']:.4f}  Deg {o['f1_DEGRADED']:.4f}->{n['f1_DEGRADED']:.4f}")
    print("kg ci", res["original"]["kg"]["ci"], "->", res["relabelled"]["kg"]["ci"])
    for k, v in res["paired_kg_minus_learned"].items():
        print("paired", k, round(v["diff"], 4), [round(x, 4) for x in v["ci"]], v["share_le_0"])
    print("ranking same:", res["original_ranking"] == res["relabelled_ranking"], res["relabelled_ranking"])


if __name__ == "__main__":
    main()
