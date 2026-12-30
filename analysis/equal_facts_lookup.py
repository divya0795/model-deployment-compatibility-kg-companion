#!/usr/bin/env python3
"""Checks asked for by the external JSS review (reviews/external_jss_R1.md, M1-M7); archived predictions and labels only.
-> results/equal_facts_lookup.json. Exploratory."""
import collections, gzip, json, os, random, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/analysis")
from load_level import error_ci, paired_ci, rows, wrong
V = ["RUNS", "FAILS", "OOM", "DEGRADED"]
L = {r["query"]: r for r in rows(f"{ROOT}/labels/labels_test.jsonl.gz") if r["label"] in V}
P = {m: {r["query"]: r["verdict"] for r in rows(f"{ROOT}/preds/{m}.jsonl.gz")} for m in ("kg", "lookup", "learned", "doclist")}
AF = {r["artifact_id"]: r["facts"] for r in map(json.loads, open(f"{ROOT}/data/artifact_facts.jsonl"))}
EF = {r["release_id"]: r["facts"] for r in map(json.loads, open(f"{ROOT}/data/engine_facts.jsonl"))}
BAD = ["Qwen2.5-7B-Instruct", "Qwen2.5-VL-3B-Instruct", "Qwen2.5-VL-7B-Instruct", "gemma-2-2b-it", "gemma-2-9b-it", "Meta-Llama-3.1-8B-Instruct",
       "gemma-3-4b-it", "Llama-3.2-3B-Instruct"]


def two(q, base=None):
    r = L[q]; f, e = AF[r["artifact_id"]], EF[r["release_id"]]
    if r["engine"] != "llama.cpp":
        return P["lookup"][q] if base else ("RUNS" if f["config"].get("model_type") in e["model_type"] else "FAILS")
    pre = f["kv"].get("tokenizer.ggml.pre"); miss = pre and pre != "default" and pre not in e["pre"]
    if base:
        return "FAILS" if miss else P["lookup"][q]
    return "FAILS" if miss or f["kv"]["general.architecture"] not in e["arch_built"] else "RUNS"


P["lookup+pre"] = {q: two(q, True) for q in L}; P["two tests"] = {q: two(q) for q in L}


def f1s(qs, m, lab=lambda q: L[q]["label"]):
    c = collections.Counter((lab(q), P[m][q]) for q in qs); o = {}
    for v in V:
        tp = c[v, v]; d = sum(n for (y, p), n in c.items() if y == v) + sum(n for (y, p), n in c.items() if p == v); o[v] = 2 * tp / d if d else 0
    return sum(o.values()) / 4


def paired_f1(qs, a, b):
    g = collections.defaultdict(collections.Counter)
    for q in qs:
        g[L[q]["base"]][L[q]["label"], P[a][q], P[b][q]] += 1
    ks, rng, d = sorted(g), random.Random(4102), []

    def m(c, i):
        o = 0
        for v in V:
            tp = y = p = 0
            for k, n in c.items():
                tp += n * (k[0] == v == k[i]); y += n * (k[0] == v); p += n * (k[i] == v)
            o += 2 * tp / (y + p) if y + p else 0
        return o / 4
    tot = collections.Counter()
    for k in ks:
        tot.update(g[k])
    for _ in range(2000):
        c = collections.Counter()
        for k in rng.choices(ks, k=len(ks)):
            c.update(g[k])
        d.append(m(c, 1) - m(c, 2))
    d.sort(); return dict(a=m(tot, 1), b=m(tot, 2), diff=m(tot, 1) - m(tot, 2), ci=[d[50], d[1949]])


res = {"load": {}}
for eng in ("llama.cpp", "mlx-lm"):
    qs = [q for q in L if L[q]["engine"] == eng]
    for m in ("kg", "lookup+pre", "two tests", "lookup", "doclist", "learned"):
        o = error_ci([(L[q]["base"], wrong(L[q]["label"], P[m][q])) for q in qs])
        for name, pred in (("before", lambda s: s.endswith("/pre")), ("after", lambda s: s.endswith("/post"))):
            z = [q for q in qs if pred(L[q]["stratum"])]; o[name] = [sum(wrong(L[q]["label"], P[m][q]) for q in z), len(z)]
        res["load"][f"{eng}|{m}"] = o
allq = list(L)
res["macro_f1"] = {m: f1s(allq, m) for m in P}; res["graph_minus_lookup+pre"] = paired_f1(allq, "kg", "lookup+pre")
m1 = [q for q in L if not (L[q]["engine"] == "mlx-lm" and L[q]["base"].split("/")[-1] in BAD)]
res["without_mislabelled_references"] = dict(removed=len(L) - len(m1), **{m: f1s(m1, m) for m in ("kg", "learned", "lookup+pre")}, paired=paired_f1(m1, "kg", "learned"))
res["cells_behind_test_queries"] = len({(r["artifact_id"], r["release_id"], r["backend"]) for r in L.values()})
gb = [q for q in L if L[q]["engine"] == "llama.cpp" and wrong(L[q]["label"], P["lookup"][q]) and not wrong(L[q]["label"], P["kg"][q])]
res["bases_behind_pre_gain"] = dict(collections.Counter(L[q]["base"] for q in gb))
json.dump(res, open(f"{ROOT}/results/equal_facts_lookup.json", "w"), indent=1)
for k, v in res["load"].items():
    print(k, v["wrong"], v["n"], round(100 * v["error"], 2), [round(100 * x, 2) for x in v["ci"]], v["before"], v["after"])
print({k: v for k, v in res.items() if k != "load"})
