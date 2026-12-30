#!/usr/bin/env python3
"""B2: the inferred contract against load logs that users pasted into llama.cpp issues (design/contract_study_design.md).
Usage: field_test.py --issues GLOB --out results/field_test.json [--split dev|test]
Writes the parsed observations (no issue text beyond the matched error line) to data/field_logs_<split>.jsonl."""
import argparse, collections, glob, gzip, json, os, random, re, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/kg")
from contract import History, violations
from field_logs import parse, resolve
STOP = {"models", "model", "and", "the"}


def scores(rows, key):
    tp = sum(r["fail"] and r[key] for r in rows); fn = sum(r["fail"] and not r[key] for r in rows)
    fp = sum(not r["fail"] and r[key] for r in rows); tn = sum(not r["fail"] and not r[key] for r in rows)
    se, sp = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, n=len(rows), accuracy=(tp + tn) / len(rows), sensitivity=se, specificity=sp, balanced=(se + sp) / 2,
                has_both=bool(tp + fn and tn + fp))


def boot(rows, key, seed=4102, B=2000):
    g = collections.defaultdict(list)
    for r in rows:
        g[r["needs"]["arch"]].append(r)
    ks = sorted(g); rng = random.Random(seed); out = collections.defaultdict(list)
    for _ in range(B):
        s = scores([r for k in rng.choices(ks, k=len(ks)) for r in g[k]], key)
        if s["has_both"]:
            for m in ("accuracy", "sensitivity", "specificity", "balanced"):
                out[m].append(s[m])
    return {m: [sorted(v)[int(.025 * len(v))], sorted(v)[int(.975 * len(v)) - 1]] for m, v in out.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--issues", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test"); a = ap.parse_args()
    dev = {r["number"] for r in map(json.loads, gzip.open(f"{ROOT}/data/issues.jsonl.gz", "rt")) if r["repo"].endswith("/llama.cpp")}
    H = History(); hc = {c: i for i, c in enumerate(json.load(open(f"{ROOT}/data/contract_history.json"))["commit12"])}
    docs = json.load(open(f"{ROOT}/data/readme_models.json")); c = collections.Counter(); rows = []

    def documented(p, name):
        i = next((v for k, v in hc.items() if k.startswith((p["hash"] or "-")[:12])), None)
        if i is None:
            i = hc[H.commit[H.idx[f"b{p['build']}"]][:12]]
        m = None
        for q, _, l in docs:
            if q <= i and l:
                m = l                      # after its removal the last published list, as in the execution study
        s = re.sub(r"[^a-z0-9]", "", f"{p['needs']['arch']} {name}".lower())
        return any(w and w in s for w in (re.sub(r"[^a-z0-9]", "", x.split()[0].lower()) for x in m or []))
    for fn in sorted(glob.glob(a.issues)):
        for l in open(fn):
            r = json.loads(l)
            if (r["number"] in dev) != (a.split == "dev"):
                continue
            c["issues"] += 1; body = r["body"] or ""; p = parse(body)
            if not p:
                continue
            c["with a model dump"] += 1; st, why = resolve(p, H)
            if st is None:
                c[why] += 1; continue
            if not p["outcome"]:
                c["outcome undetermined"] += 1; continue
            c["usable"] += 1; v = violations(st, p["needs"]); m = re.search(r"general\.name\s+str\s*=\s*([^\n]{0,80})", body)
            rows.append(dict(issue=r["number"], created=r["createdAt"][:10], **{k: p[k] for k in ("needs", "build", "hash", "outcome", "kind", "error", "backend")},
                             predicted=v, fail=p["outcome"] == "contract", contract=bool(v), always=False, documented=not documented(p, m.group(1) if m else "")))
    with open(f"{ROOT}/data/field_logs_{a.split}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    res = dict(counts=dict(c), outcomes=dict(collections.Counter(r["outcome"] for r in rows)), kinds=dict(collections.Counter(r["kind"] for r in rows if r["fail"])),
               architectures=len({r["needs"]["arch"] for r in rows}))
    for k in ("contract", "documented", "always"):
        res[k] = dict(scores(rows, k), ci=boot(rows, k))
    ok = [r for r in rows if not r["contract"]]
    res["compatible_but_other_failure"] = [sum(r["outcome"] == "other_failure" for r in ok), len(ok)]
    res["by_backend"] = {b: scores([r for r in rows if r["backend"] == b], "contract") for b in sorted({r["backend"] for r in rows})}
    res["disagreements"] = [{k: r[k] for k in ("issue", "build", "hash", "needs", "outcome", "error", "predicted")} for r in rows if r["fail"] != r["contract"]]
    res["kind_agrees"] = [sum(r["kind"] in r["predicted"] for r in rows if r["fail"] and r["contract"]), sum(r["fail"] and r["contract"] for r in rows)]
    json.dump(res, open(a.out, "w"), indent=1); print(json.dumps({k: v for k, v in res.items()}, indent=None)[:6000])


if __name__ == "__main__":
    main()
