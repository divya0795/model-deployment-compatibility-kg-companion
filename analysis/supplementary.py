#!/usr/bin/env python3
"""Supplementary and exploratory analyses requested in review round 1 (2026-12-25). Reads the
frozen test labels (after kg/freeze.py check) and the archived predictions; changes no model.

- per-class F1 of every method on all test queries;
- the architecture ablation (preds/kg-no-arch.jsonl, from analysis/ablate_arch.py), with CI;
- RQ3 for the archived predictions (PYTHONHASHSEED=0) and an exploratory deterministic variant
  that reports, among the derived Fails causes, the one the engine checks first (load order below);
- the newest releases (llama.cpp b12885, mlx-lm 0.32.2) alone;
- label sensitivity: macro-F1 of every method under re-labelled sets (--sens name=LABELS_DIR),
  point estimates; LLM methods are scored on the shared sample.

Usage: supplementary.py --labels LABELS_DIR --preds PRED_DIR --llm-sample llm_inputs.jsonl
                        [--sens delta0.05=DIR ...] --out results/supplementary.json
"""
import argparse, glob, json, os, sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kg"))
import freeze
from evaluate import V, macro_f1, scores, boot, CAUSE

# Order in which the engines reject a file. llama.cpp: gguf_init checks the container version and
# every tensor's type before llama_model_loader reads general.architecture; the vocabulary (and its
# pre-tokenizer) is loaded after the architecture; backend operations fail last, at graph compute.
LOAD_ORDER = ["file_format", "tensor_type", "unknown_arch", "unknown_pretokenizer", "backend_op"]
NEWEST = {"llama.cpp@b12885", "mlx-lm@0.32.2+mlx@0.32.5"}


def per_class_f1(pairs):
    out = {}
    for c in V:
        tp = sum(1 for y, p in pairs if y == c and p == c)
        fp = sum(1 for y, p in pairs if y != c and p == c)
        fn = sum(1 for y, p in pairs if y == c and p != c)
        out[c] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
    return out


def load_preds(d):
    P = defaultdict(dict)
    for p in glob.glob(f"{d}/*.jsonl"):
        for r in map(json.loads, open(p)):
            P[r["method"]][r["query"]] = r
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--llm-sample", required=True)
    ap.add_argument("--sens", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    frozen = freeze.check()
    labs = {x["query"]: x for x in map(json.loads, open(f"{a.labels}/labels_test.jsonl"))}
    P = load_preds(a.preds)
    sample = [q for q in (json.loads(l)["query"] for l in open(a.llm_sample)) if q in labs]
    res = dict(frozen_commit=frozen, per_class_f1={}, newest_releases={}, sensitivity={})
    for m, pm in sorted(P.items()):
        qs = sample if m.startswith("llm_") else [q for q in labs if q in pm]
        pairs = [(labs[q]["label"], pm.get(q, {}).get("verdict")) for q in qs]
        res["per_class_f1"][m] = dict(scope="sample" if m.startswith("llm_") else "all", **per_class_f1(pairs))
        if not m.startswith("llm_"):
            nr = [(labs[q]["label"], pm[q]["verdict"]) for q in qs if labs[q]["release_id"] in NEWEST]
            res["newest_releases"][m] = dict(n=len(nr), macro_f1=macro_f1(nr),
                                             accuracy=sum(y == p for y, p in nr) / len(nr))
    rows = [dict(labs[q], pred=P["kg-no-arch"][q]["verdict"]) for q in labs if q in P["kg-no-arch"]]
    res["kg_no_arch"] = dict(all=scores(rows), all_ci=boot(rows),
                             delta=scores(rows)["macro_f1"] - scores(
                                 [dict(labs[q], pred=P["kg"][q]["verdict"]) for q in labs if q in P["kg"]])["macro_f1"])
    n = single = order = 0
    per_cause = defaultdict(lambda: [0, 0])
    for q, L in labs.items():
        p = P["kg"].get(q)
        if not p or p["verdict"] != "FAILS" or L["label"] != "FAILS":
            continue
        n += 1
        single += CAUSE.get(p["cause"]) == L["cause"]
        cs = [c for c, _ in p["all_fail_causes"]]
        first = min(cs, key=lambda c: LOAD_ORDER.index(c) if c in LOAD_ORDER else 99) if cs else None
        order += first == L["cause"]
        per_cause[L["cause"]][0] += 1
        per_cause[L["cause"]][1] += first == L["cause"]
    res["rq3_fails"] = dict(n=n, archived_seed0_single_cause=single / n, load_order_exploratory=order / n,
                            load_order=LOAD_ORDER, load_order_by_log_cause={k: dict(n=v[0], correct=v[1])
                                                                            for k, v in per_cause.items()})
    for spec in a.sens:
        name, d = spec.split("=", 1)
        sl = {x["query"]: x for x in map(json.loads, open(f"{d}/labels_test.jsonl"))}
        sl = {q: x for q, x in sl.items() if x["label"] != "UNLABELLED"}
        out = {}
        for m, pm in sorted(P.items()):
            qs = [q for q in sample if q in sl] if m.startswith("llm_") else [q for q in sl if q in pm]
            pairs = [(sl[q]["label"], pm.get(q, {}).get("verdict")) for q in qs]
            out[m] = dict(n=len(pairs), macro_f1=macro_f1(pairs))
        counts = defaultdict(int)
        for x in sl.values():
            counts[x["label"]] += 1
        res["sensitivity"][name] = dict(labels=counts, methods=out)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(dict(rq3=res["rq3_fails"], no_arch=res["kg_no_arch"]["all"]["macro_f1"],
                          delta=res["kg_no_arch"]["delta"]), indent=1))


if __name__ == "__main__":
    main()
