#!/usr/bin/env python3
"""Model-model agreement of the two issue extractors as Cohen's kappa (review round 1, m5), with the
same pairing and normalisation as kg/validate_issues.py (fields other than `relevant` only where
both models call the issue relevant; values compared as lower-cased strings).

Usage: issue_kappa.py --a results/extract_gpt-oss-20b.jsonl --b results/extract_qwen3-14b.jsonl --out results/issue_kappa.json
"""
import argparse, json
from collections import Counter


def kappa(pairs):
    n = len(pairs)
    po = sum(x == y for x, y in pairs) / n
    ca, cb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    pe = sum(ca[k] * cb[k] for k in ca) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else None


ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True)
ap.add_argument("--b", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
A = {(r["repo"], r["number"]): r for r in map(json.loads, open(a.a))}
B = {(r["repo"], r["number"]): r for r in map(json.loads, open(a.b))}
res = {}
for f in ("relevant", "arch", "quant", "backend", "symptom"):
    pairs = []
    for k in A.keys() & B.keys():
        p1, p2 = A[k].get("parsed") or {}, B[k].get("parsed") or {}
        if f != "relevant" and not (p1.get("relevant") and p2.get("relevant")):
            continue
        pairs.append((str(p1.get(f)).lower(), str(p2.get(f)).lower()))
    res[f] = dict(n=len(pairs), agreement=sum(x == y for x, y in pairs) / len(pairs), kappa=kappa(pairs))
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps(res, indent=1))
