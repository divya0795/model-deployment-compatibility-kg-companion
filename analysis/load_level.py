#!/usr/bin/env python3
"""Exploratory: the load question on its own (added 2026-12-28, after the results were known).

Collapses the four verdicts to FAILS against not-FAILS and reports, per method, the share of test
queries on which the collapsed verdict is wrong, overall and per engine, with 95% cluster-bootstrap
intervals over base models (2,000 resamples, seed 4102, the interval method of evaluate.py), and
the paired difference from the graph under the same resamples. Also
the full confusion matrix, the share of problem queries (label not RUNS) a method flags with any
non-RUNS verdict, and how often its RUNS verdict is right. Reads archived predictions and labels
only; changes no model, rule or label. Standard library only.

Usage: load_level.py [--companion COMP] [--out results/load_level.json]
"""
import argparse, gzip, json, os, random
from collections import Counter, defaultdict

V = ["RUNS", "FAILS", "OOM", "DEGRADED"]
B, SEED = 2000, 4102
METHODS = ["kg", "learned", "lookup", "doclist", "decide", "kg-no-arch", "kg-no-pre", "kg-no-types",
           "kg-no-kernels", "kg-no-files", "kg-no-mem", "kg-no-quant", "kg-no-issues"]


def rows(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(x) for x in f]


def wrong(y, p):
    return (y == "FAILS") != (p == "FAILS")


def error_ci(items):
    # items: (base, wrong?) pairs; per-base counts, then resample bases
    n, w = Counter(), Counter()
    for b, bad in items:
        n[b] += 1
        w[b] += bad
    bases, rng, d = sorted(n), random.Random(SEED), []
    for _ in range(B):
        s = [rng.choice(bases) for _ in bases]
        d.append(sum(w[b] for b in s) / sum(n[b] for b in s))
    d.sort()
    return dict(n=sum(n.values()), wrong=sum(w.values()), error=sum(w.values()) / sum(n.values()),
                ci=[d[int(0.025 * B)], d[int(0.975 * B) - 1]])


def paired_ci(base, a, b):
    # a, b: query -> wrong?; difference of error rates b - a, the same resampled bases for both
    n, d = Counter(), Counter()
    for q, x in base.items():
        n[x] += 1
        d[x] += b[q] - a[q]
    bases, rng, out = sorted(n), random.Random(SEED), []
    for _ in range(B):
        s = [rng.choice(bases) for _ in bases]
        out.append(sum(d[x] for x in s) / sum(n[x] for x in s))
    out.sort()
    return dict(diff=sum(d.values()) / sum(n.values()), ci=[out[int(0.025 * B)], out[int(0.975 * B) - 1]],
                share_le_0=sum(x <= 0 for x in out) / B)


def main():
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    ap = argparse.ArgumentParser()
    ap.add_argument("--companion", default=here)
    ap.add_argument("--out", default=os.path.join(here, "results", "load_level.json"))
    a = ap.parse_args()
    labs = {r["query"]: r for r in rows(f"{a.companion}/labels/labels_test.jsonl.gz") if r["label"] in V}
    preds = {m: {r["query"]: r["verdict"] for r in rows(f"{a.companion}/preds/{m}.jsonl.gz")} for m in METHODS}
    for r in rows(f"{a.companion}/results/learned_facts_preds.jsonl.gz"):
        preds.setdefault(r["method"], {})[r["query"]] = r["verdict"]
    out = {}
    for m, p in preds.items():
        missing = [q for q in labs if q not in p]
        assert not missing, (m, len(missing))
        c = Counter((r["label"], p[q]) for q, r in labs.items())
        bad = sum(n for (y, _), n in c.items() if y != "RUNS")
        said = sum(n for (_, x), n in c.items() if x == "RUNS")
        res = dict(confusion={y: {x: c[(y, x)] for x in V} for y in V},
                   problems_flagged=sum(n for (y, x), n in c.items() if y != "RUNS" and x != "RUNS") / bad,
                   runs_precision=c[("RUNS", "RUNS")] / said if said else None)
        for scope in ("all", "llama.cpp", "mlx-lm"):
            res[scope] = error_ci([(r["base"], wrong(r["label"], p[q])) for q, r in labs.items()
                                   if scope in ("all", r["engine"])])
            if m != "kg":
                qs = {q: r["base"] for q, r in labs.items() if scope in ("all", r["engine"])}
                res[scope]["minus_kg"] = paired_ci(qs, {q: wrong(labs[q]["label"], preds["kg"][q]) for q in qs},
                                                   {q: wrong(labs[q]["label"], p[q]) for q in qs})
        out[m] = res
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    for m, r in out.items():
        print(m, *(f"{s} {100*r[s]['error']:.2f}% [{100*r[s]['ci'][0]:.2f}, {100*r[s]['ci'][1]:.2f}] ({r[s]['wrong']}/{r[s]['n']})"
                   for s in ("all", "llama.cpp", "mlx-lm")), f"flagged {r['problems_flagged']:.3f} runs-prec {r['runs_precision']:.3f}", sep=" | ")


if __name__ == "__main__":
    main()
