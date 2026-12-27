#!/usr/bin/env python3
"""RQ3 under the evaluator's hash-order dependence (study-design change log, 2026-12-25).

When several Fails rules fire for one query, the cause the graph reports is the first derivation
recorded, and that order follows Python's string hashing. This script builds the full graph under
PYTHONHASHSEED 0..N-1, checks that every verdict is identical, and reports for correct Fails on test
queries (a) the pre-registered single-cause measure (reported cause = log cause) per seed, and
(b) the exploratory any-cause measure (log cause is among all derived causes), which does not
depend on the seed.

Usage: rq3_seeds.py --companion COMP --labels LABELS_TEST --out rq3_seeds.json [--seeds 10]
"""
import argparse, json, os, statistics, subprocess, sys, tempfile

CAUSE = dict(unknown_arch="unknown_arch", unknown_pretokenizer="unknown_pretokenizer",
             tensor_type="tensor_type", file_format="file_format", backend_op="backend_op")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--companion", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    comp = os.path.abspath(a.companion)
    lab = {json.loads(l)["query"]: json.loads(l) for l in open(a.labels)}
    lab = {q: r for q, r in lab.items() if r.get("split") == "test" and r["label"] != "UNLABELLED"}
    base, per_seed, anyc = None, [], None
    with tempfile.TemporaryDirectory() as tmp:
        for s in range(a.seeds):
            out = f"{tmp}/kg_{s}.jsonl"
            subprocess.run([sys.executable, f"{comp}/kg/build_kg.py", "--data", f"{comp}/data",
                            "--params", f"{comp}/kg/params.json", "--out", out],
                           env=dict(os.environ, PYTHONHASHSEED=str(s)), check=True, capture_output=True)
            P = {json.loads(l)["query"]: json.loads(l) for l in open(out)}
            v = {q: p["verdict"] for q, p in P.items()}
            same = base is None or v == base
            base = base or v
            ok = n = hit = 0
            for q, L in lab.items():
                p = P.get(q)
                if not p or p["verdict"] != "FAILS" or L["label"] != "FAILS":
                    continue
                n += 1
                ok += CAUSE.get(p["cause"]) == L["cause"]
                hit += L["cause"] in {c for c, _ in p["all_fail_causes"]}
            per_seed.append(dict(seed=s, verdicts_identical=same, n=n, single_cause_correct=ok,
                                 single_cause_share=ok / n))
            anyc = dict(n=n, correct=hit, share=hit / n)
    sh = [x["single_cause_share"] for x in per_seed]
    res = dict(seeds=a.seeds, all_verdicts_identical=all(x["verdicts_identical"] for x in per_seed),
               single_cause=dict(mean=statistics.mean(sh), min=min(sh), max=max(sh), per_seed=per_seed),
               any_cause_exploratory=anyc)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "single_cause"} |
                     dict(single_cause={k: v for k, v in res["single_cause"].items() if k != "per_seed"}), indent=1))


if __name__ == "__main__":
    main()
