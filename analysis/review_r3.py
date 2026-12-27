#!/usr/bin/env python3
"""Re-analyses requested by the external review (2026-12-25, P1-P6). Reads the frozen test labels
(after the freeze check), the archived predictions and the run records; changes no model or label.

- P1  paired cluster bootstrap: for each method, the macro-F1 difference KG - method, resampling
      base models (2,000 resamples, seed 4102; the same resample is applied to both methods), on
      all test queries and on the shared LLM sample. Reported with the share of resamples <= 0.
- P2  reference perplexities: the reference per (base, engine family) recomputed from the run
      records with make_labels.py's rule (written to results/references.csv), the cross-engine
      ratio where both exist, and a sensitivity that drops every base whose reference is
      discrepant (cross-engine ratio outside [0.95, 1.05]) or above PPL 50.
- P5  sensitivity without the bases the Hub tags image-text-to-text (data/base_pipeline_tags.json).
- P6  counts: distinct cells, repeat runs, per-backend split; OOM queries the KG predicts to fit.

Usage: review_r3.py --labels LABELS --preds PREDS --llm-sample llm_inputs.jsonl --runs RUNS_DIR
                    --companion COMP --out results/review_r3.json
"""
import argparse, csv, glob, json, math, os, random, sys
from collections import defaultdict, Counter

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kg"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "exec"))
import freeze, label
from evaluate import macro_f1, scores, boot, B, SEED
from supplementary import load_preds, per_class_f1

SLOT_RANK = {"ref": 0, "q8": 1}


def _f1_from_counts(c):
    # c: Counter over (label, pred); same definition as evaluate.macro_f1
    f = []
    for v in ("RUNS", "FAILS", "OOM", "DEGRADED"):
        tp = c[(v, v)]
        fp = sum(n for (y, p), n in c.items() if y != v and p == v)
        fn = sum(n for (y, p), n in c.items() if y == v and p != v)
        if tp + fp + fn:
            f.append(2 * tp / (2 * tp + fp + fn))
    return sum(f) / len(f) if f else None


def paired(labs, qs, pa, pb):
    # per-base confusion counts, then resample bases: identical to resampling the queries by base
    ca, cb = defaultdict(Counter), defaultdict(Counter)
    for q in qs:
        b, y = labs[q]["base"], labs[q]["label"]
        ca[b][(y, pa.get(q, {}).get("verdict"))] += 1
        cb[b][(y, pb.get(q, {}).get("verdict"))] += 1
    bases = sorted(ca)
    rng = random.Random(SEED)
    d = []
    for _ in range(B):
        sa, sb = Counter(), Counter()
        for b in (rng.choice(bases) for _ in bases):
            sa.update(ca[b])
            sb.update(cb[b])
        d.append(_f1_from_counts(sa) - _f1_from_counts(sb))
    d.sort()
    pt = (macro_f1([(labs[q]["label"], pa.get(q, {}).get("verdict")) for q in qs])
          - macro_f1([(labs[q]["label"], pb.get(q, {}).get("verdict")) for q in qs]))
    return dict(n_queries=len(qs), n_bases=len(bases), diff=pt,
                ci=[d[int(0.025 * B)], d[int(0.975 * B) - 1]], share_le_0=sum(x <= 0 for x in d) / B)


def references(runs_dir, comp):
    arts = {x["artifact_id"]: x for x in map(json.loads, open(f"{comp}/data/artifacts.jsonl"))}
    rels = {r["release_id"]: r for r in map(json.loads, open(f"{comp}/data/releases_built.jsonl")) if r.get("usable")}
    newest = {}
    for rid, r in rels.items():
        if r["engine"] not in newest or r["release_date"] > rels[newest[r["engine"]]]["release_date"]:
            newest[r["engine"]] = rid
    ref, cells, reps, backend_cells = {}, set(), 0, Counter()
    for p in glob.glob(f"{runs_dir}/*.json"):
        r = json.load(open(p))
        key = (r["artifact_id"], r["release_id"], r["backend"])
        if r.get("repeat", 0):
            reps += 1
            continue
        cells.add(key)
        backend_cells[(rels[r["release_id"]]["engine"], r["backend"])] += 1
        eng = rels[r["release_id"]]["engine"]
        if r["release_id"] != newest[eng] or r["backend"] != ("cpu" if eng == "llama.cpp" else "gpu"):
            continue
        r.update(label.parse_run(r))
        if r["status"] != "ok" or not r["ppl"] or not math.isfinite(r["ppl"]):
            continue
        art = arts[r["artifact_id"]]
        rank = SLOT_RANK.get(art["slot"], 9)
        k = (art["base"], eng)
        if rank < 9 and (k not in ref or rank < ref[k][0]):
            ref[k] = (rank, r["ppl"], r["artifact_id"], art["slot"], art["quant"])
    return ref, dict(distinct_cells=len(cells), repeat_runs=reps, records=len(cells) + reps,
                     cells_by_engine_backend={f"{e}/{b}": n for (e, b), n in sorted(backend_cells.items())})


def subset_scores(labs, P, keep, sample):
    out = {}
    for m, pm in sorted(P.items()):
        qs = [q for q in (sample if m.startswith("llm_") else labs) if q in labs and keep(labs[q]) and
              (m.startswith("llm_") or q in pm)]
        pairs = [(labs[q]["label"], pm.get(q, {}).get("verdict")) for q in qs]
        out[m] = dict(n=len(pairs), macro_f1=macro_f1(pairs), f1_DEGRADED=per_class_f1(pairs)["DEGRADED"])
    rows = [dict(labs[q], pred=P["kg"][q]["verdict"]) for q in labs if keep(labs[q]) and q in P["kg"]]
    out["kg"]["ci"] = boot(rows)
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("labels", "preds", "llm_sample", "runs", "companion", "out"):
        ap.add_argument("--" + k.replace("_", "-"), required=True)
    a = ap.parse_args()
    res = dict(frozen_commit=freeze.check())
    labs = {x["query"]: x for x in map(json.loads, open(f"{a.labels}/labels_test.jsonl"))}
    P = load_preds(a.preds)
    sample = [q for q in (json.loads(l)["query"] for l in open(a.llm_sample)) if q in labs]

    # P1
    res["paired_all"], res["paired_sample"] = {}, {}
    for m in sorted(P):
        if m == "kg" or m.startswith("kg-"):
            continue
        if not m.startswith("llm_"):
            res["paired_all"][m] = paired(labs, [q for q in labs if q in P[m]], P["kg"], P[m])
        res["paired_sample"][m] = paired(labs, sample, P["kg"], P[m])

    # P2 + P6 counts
    ref, counts = references(a.runs, a.companion)
    res["counts"] = counts
    bases = sorted({b for b, _ in ref})
    flagged, rows = set(), []
    for b in bases:
        l, m = ref.get((b, "llama.cpp")), ref.get((b, "mlx-lm"))
        ratio = (m[1] / l[1]) if l and m else None
        bad = (ratio is not None and not 0.95 <= ratio <= 1.05) or any(x and x[1] > 50 for x in (l, m))
        if bad:
            flagged.add(b)
        rows.append(dict(base=b, llama_slot=l[3] if l else "", llama_quant=l[4] if l else "",
                         llama_ppl=round(l[1], 4) if l else "", mlx_slot=m[3] if m else "",
                         mlx_quant=m[4] if m else "", mlx_ppl=round(m[1], 4) if m else "",
                         mlx_over_llama=round(ratio, 4) if ratio else "", flagged=bad))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(os.path.join(os.path.dirname(a.out), "references.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    res["references"] = dict(n_pairs=len(ref), n_bases=len(bases),
                             both_engines=sum(1 for r in rows if r["mlx_over_llama"] != ""),
                             flagged=sorted(flagged),
                             flagged_test_queries=sum(1 for x in labs.values() if x["base"] in flagged))
    res["sens_no_flagged_refs"] = subset_scores(labs, P, lambda x: x["base"] not in flagged, sample)

    # P5
    tags = json.load(open(f"{a.companion}/data/base_pipeline_tags.json"))
    vlm = {b for b, t in tags.items() if t == "image-text-to-text"}
    res["vlm_bases"] = sorted(vlm)
    res["vlm_test_queries"] = sum(1 for x in labs.values() if x["base"] in vlm)
    res["sens_no_vlm"] = subset_scores(labs, P, lambda x: x["base"] not in vlm, sample)

    # P6: OOM queries the KG predicts to fit
    c = Counter(P["kg"][q]["verdict"] for q, x in labs.items() if x["label"] == "OOM" and q in P["kg"])
    res["oom_labels_kg_pred"] = dict(c)
    res["oom_label_sources"] = dict(Counter(x["cause"] for x in labs.values() if x["label"] == "OOM"))
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("counts", "references", "oom_labels_kg_pred", "oom_label_sources")}, indent=1))
    for k in ("paired_all", "paired_sample"):
        for m, v in res[k].items():
            print(k, m, round(v["diff"], 3), [round(x, 3) for x in v["ci"]], v["share_le_0"])
    for k in ("sens_no_flagged_refs", "sens_no_vlm"):
        for m, v in res[k].items():
            print(k, m, v["n"], round(v["macro_f1"], 3), v.get("ci"))


if __name__ == "__main__":
    main()
