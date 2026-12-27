#!/usr/bin/env python3
"""Exploratory (not pre-registered): how much the 1,024-token output limit costs the LLM baselines.

The pre-registered scoring counts an answer with no parseable JSON verdict as wrong. Almost every
such answer from gpt-oss-20b stopped at the token limit while still reasoning. This script scores
each LLM output three ways on the shared sample: (1) as pre-registered; (2) "lenient": a missing
verdict is recovered from the truncated text (a partial final-channel {"verdict": "X"}, else the last
"verdict: X" / "verdict is X" in the reasoning), and still counts as wrong if none is found;
(3) "answered only": macro-F1 over the queries with a parsed verdict, an upper bound that drops the
hardest cases. It also writes the lenient predictions so evaluate.py can score them with CIs.

Usage: llm_truncation.py --labels LABELS_TEST --llm-dir DIR --sample llm_inputs.jsonl --out OUT.json
                         [--lenient-dir DIR_FOR_LENIENT_PREDS]
"""
import argparse, glob, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import macro_f1  # noqa: E402

V = ("RUNS", "FAILS", "OOM", "DEGRADED")
PAT = [re.compile(r'"verdict"\s*:\s*"(RUNS|FAILS|OOM|DEGRADED)"'),
       re.compile(r'\bverdict(?:\s*(?::|is|=|would be|should be|likely))+\s*\**\s*(RUNS|FAILS|OOM|DEGRADED)\b', re.I)]


def recover(raw):
    final = re.split(r"<\|channel\|>final<\|message\|>", raw)
    if len(final) > 1:
        m = PAT[0].findall(final[-1])
        if m:
            return m[-1]
    for p in PAT:
        m = p.findall(raw)
        if m:
            return m[-1].upper()
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--llm-dir", required=True)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lenient-dir")
    a = ap.parse_args()
    labs = {json.loads(l)["query"]: json.loads(l) for l in open(a.labels)}
    sample = [q for q in (json.loads(l)["query"] for l in open(a.sample)) if q in labs]
    res = {}
    for f in sorted(glob.glob(f"{a.llm_dir}/llm_direct_*.jsonl") + glob.glob(f"{a.llm_dir}/llm_rag_*.jsonl")):
        P = {json.loads(l)["query"]: json.loads(l) for l in open(f)}
        method = next(iter(P.values()))["method"]
        pre = [(labs[q]["label"], P[q]["verdict"] if q in P else None) for q in sample]
        len_preds, recovered = {}, 0
        for q in sample:
            v = P[q]["verdict"] if q in P else None
            if v is None and q in P:
                v = recover(P[q]["raw"])
                recovered += v is not None
            len_preds[q] = v
        lenient = [(labs[q]["label"], len_preds[q]) for q in sample]
        answered = [(y, p) for y, p in pre if p is not None]
        res[method] = dict(n=len(sample), unparsed=sum(p is None for _, p in pre), recovered=recovered,
                           at_limit=sum(1 for q in sample if q in P and P[q]["verdict"] is None
                                        and P[q]["tokens_out"] >= 1024),
                           pre_registered=macro_f1(pre), lenient=macro_f1(lenient),
                           answered_only=macro_f1(answered), n_answered=len(answered))
        if a.lenient_dir:
            os.makedirs(a.lenient_dir, exist_ok=True)
            with open(f"{a.lenient_dir}/{method}-lenient.jsonl", "w") as o:
                for q in sample:
                    o.write(json.dumps(dict(query=q, method=f"{method}-lenient", verdict=len_preds[q])) + "\n")
    json.dump(res, open(a.out, "w"), indent=1)
    for m, r in res.items():
        print(f"{m:26s} unparsed {r['unparsed']:4d} (at limit {r['at_limit']}, recovered {r['recovered']}) "
              f"pre-reg {r['pre_registered']:.3f} lenient {r['lenient']:.3f} answered-only {r['answered_only']:.3f} "
              f"(n={r['n_answered']})")


if __name__ == "__main__":
    main()
