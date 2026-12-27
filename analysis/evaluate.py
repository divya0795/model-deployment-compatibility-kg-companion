#!/usr/bin/env python3
"""Evaluation (study_design.md, Measures and statistics). Refuses to read test labels unless the
freeze check passes (kg/freeze.py).

For every method's predictions: macro-F1 over the four verdicts, per-class recall and accuracy, on
all test queries, on the hard subset (documented-support baseline wrong) and on the four strata;
95% CIs by cluster bootstrap over base models (2,000 resamples, seed 4102). On the shared LLM
sample, every method is scored on the same queries and compared with the KG by McNemar's exact
test. RQ3: explanation correctness of the KG's derivation (cause mapping below, fixed before any
test outcome). Unparseable LLM answers count as wrong.

Usage: evaluate.py --labels LABELS_DIR --preds PRED_DIR --out results.json [--split test|dev]
"""
import argparse, glob, json, os, random, sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kg"))
import freeze

V = ["RUNS", "FAILS", "OOM", "DEGRADED"]
B, SEED = 2000, 4102
# KG cause -> label cause it must equal (RQ3). OOM: the label is OOM. DEGRADED by the quantization
# model: the run is DEGRADED and not UNEXPECTED; DEGRADED by an issue fact: the run is UNEXPECTED.
CAUSE = dict(unknown_arch="unknown_arch", unknown_pretokenizer="unknown_pretokenizer", tensor_type="tensor_type",
             file_format="file_format", backend_op="backend_op")


def macro_f1(pairs):
    f = []
    for c in V:
        tp = sum(1 for y, p in pairs if y == c and p == c)
        fp = sum(1 for y, p in pairs if y != c and p == c)
        fn = sum(1 for y, p in pairs if y == c and p != c)
        if tp + fp + fn == 0:
            continue
        f.append(2 * tp / (2 * tp + fp + fn))
    return sum(f) / len(f) if f else None


def scores(rows):
    pairs = [(r["label"], r["pred"]) for r in rows]
    out = dict(n=len(pairs), macro_f1=macro_f1(pairs),
               accuracy=sum(y == p for y, p in pairs) / len(pairs) if pairs else None)
    for c in V:
        n = sum(1 for y, _ in pairs if y == c)
        out[f"recall_{c}"] = (sum(1 for y, p in pairs if y == c and p == c) / n) if n else None
        out[f"n_{c}"] = n
    return out


def boot(rows, stat="macro_f1"):
    by = defaultdict(list)
    for r in rows:
        by[r["base"]].append(r)
    bases = sorted(by)
    if len(bases) < 2:
        return None
    rng = random.Random(SEED)
    vals = []
    for _ in range(B):
        s = [x for b in (rng.choice(bases) for _ in bases) for x in by[b]]
        v = scores(s)[stat]
        if v is not None:
            vals.append(v)
    vals.sort()
    return [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]]


def mcnemar(a, b):
    from scipy.stats import binomtest
    n01 = sum(1 for x, y in zip(a, b) if x and not y)
    n10 = sum(1 for x, y in zip(a, b) if y and not x)
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return dict(kg_only_correct=n01, other_only_correct=n10, p=p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--llm-sample", help="llm_inputs.jsonl (defines the shared sample)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.split == "test":
        frozen = freeze.check()
    else:
        frozen = None
    labs = {x["query"]: x for x in map(json.loads, open(f"{a.labels}/labels_{a.split}.jsonl"))}
    preds = defaultdict(dict)
    for p in glob.glob(f"{a.preds}/*.jsonl"):
        for r in map(json.loads, open(p)):
            preds[r["method"]][r["query"]] = r
    doc = preds.get("doclist", {})
    res = dict(split=a.split, frozen_commit=frozen, methods={})
    sample = None
    if a.llm_sample and os.path.exists(a.llm_sample):
        sample = [json.loads(l)["query"] for l in open(a.llm_sample)]
        sample = [q for q in sample if q in labs]
    for m, P in sorted(preds.items()):
        rows = [dict(labs[q], pred=P[q]["verdict"] if q in P else None) for q in labs if q in P]
        if not rows:
            continue
        hard = [r for r in rows if r["query"] in doc and doc[r["query"]]["verdict"] != r["label"]]
        e = dict(all=scores(rows), all_ci=boot(rows), hard=scores(hard), hard_ci=boot(hard),
                 coverage=len(rows) / len(labs))
        for s in sorted({r["stratum"] for r in rows}):
            sr = [r for r in rows if r["stratum"] == s]
            e[f"stratum_{s}"] = scores(sr)
            e[f"stratum_{s}_ci"] = boot(sr)
        for eng in ("llama.cpp", "mlx-lm"):
            er = [r for r in rows if r["engine"] == eng]
            if er:
                e[f"engine_{eng}"] = scores(er)
        if sample:
            sr = [dict(labs[q], pred=P[q]["verdict"] if q in P else None) for q in sample]
            e["llm_sample"] = scores(sr)
            e["llm_sample_ci"] = boot(sr)
            if m != "kg" and "kg" in preds:
                kg_ok = [preds["kg"].get(q, {}).get("verdict") == labs[q]["label"] for q in sample]
                ot_ok = [(P.get(q, {}).get("verdict") == labs[q]["label"]) for q in sample]
                e["mcnemar_vs_kg_on_sample"] = mcnemar(kg_ok, ot_ok)
        res["methods"][m] = e
    # RQ3: explanation correctness
    if "kg" in preds:
        ok, n = defaultdict(int), defaultdict(int)
        for q, lab in labs.items():
            p = preds["kg"].get(q)
            if not p or p["verdict"] != lab["label"] or p["verdict"] == "RUNS":
                continue
            c = p["cause"]
            if p["verdict"] == "FAILS":
                good = CAUSE.get(c) == lab["cause"] if c in CAUSE else None
            elif p["verdict"] == "OOM":
                good = True
            else:
                good = (not lab["unexpected"]) if c in ("quantization", "missing_pretokenizer") else bool(lab["unexpected"])
            key = f"{p['verdict']}/{c}"
            if good is None:
                key += " (issue: no log cause to compare)"
                n[key] += 1
                continue
            n[key] += 1
            ok[key] += good
        res["rq3"] = {k: dict(n=n[k], correct=ok[k], share=ok[k] / n[k] if n[k] else None) for k in sorted(n)}
        tot_n = sum(v for k, v in n.items() if "no log cause" not in k)
        res["rq3_overall"] = sum(ok.values()) / tot_n if tot_n else None
    json.dump(res, open(a.out, "w"), indent=1)
    for m, e in res["methods"].items():
        print(f"{m:28s} n={e['all']['n']:6d} macroF1={e['all']['macro_f1']:.3f} acc={e['all']['accuracy']:.3f}"
              + (f" hardF1={e['hard']['macro_f1']:.3f}" if e["hard"]["n"] and e["hard"]["macro_f1"] is not None else ""))


if __name__ == "__main__":
    main()
