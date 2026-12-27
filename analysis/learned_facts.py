#!/usr/bin/env python3
"""Exploratory baseline requested by the external review (2026-12-25, P7): the learned classifier
of run_baselines.py (gradient-boosted trees, 300 trees, random_state 4102, trained on development
labels only) given the graph's facts as extra features, so that facts are held equal and the
comparison isolates what the rule layer adds. Not pre-registered; changes no frozen artifact.

Extra features per query:
  - one indicator per Fails cause the graph's base facts support (unknown_arch, unknown_pretokenizer,
    tensor_type, file_format, backend_op), read from the archived KG derivation (all_fail_causes);
    each hard rule is a join with one negated fact (for example "architecture not built"), so the
    indicator is the fact itself;
  - the calibrated memory estimate divided by the device budget (kg/params.json);
  - the calibrated expected perplexity ratio of the quantization model.
A third variant (learned_facts_noage) holds the artifact-to-release age feature constant.

Usage: learned_facts.py --data companion/data --labels LABELS --preds PREDS --params kg/params.json
                        --out results/learned_facts.json [--write-preds PRED_DIR]
"""
import argparse, json, math, os, sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kg"))
import build_kg as K, freeze
from evaluate import scores, boot
from review_r3 import paired
from supplementary import load_preds, per_class_f1

T = "2026-01-01"
CAUSES = ["unknown_arch", "unknown_pretokenizer", "tensor_type", "file_format", "backend_op"]


def months(d1, d2):
    y1, m1 = map(int, d1[:7].split("-"))
    y2, m2 = map(int, d2[:7].split("-"))
    return (y2 - y1) * 12 + (m2 - m1)


def main():
    ap = argparse.ArgumentParser()
    for k in ("data", "labels", "preds", "params", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--write-preds")
    a = ap.parse_args()
    frozen = freeze.check()
    p = K.load_params(a.params)
    arts = {x["artifact_id"]: x for x in K.load_jsonl(f"{a.data}/artifacts.jsonl")}
    afs = {x["artifact_id"]: x for x in K.load_jsonl(f"{a.data}/artifact_facts.jsonl") if x.get("facts")}
    rels = {e["release_id"]: e for e in K.load_jsonl(f"{a.data}/engine_facts.jsonl")}
    dev_archs = {x["base_arch"] for x in arts.values() if x["base_split"] == "dev" and x["date"] < T}
    P = load_preds(a.preds)
    kg = P["kg"]

    def feat(q, extra, age=True):
        aid, rid, b, ram = q.split("|")
        art, af, e, ram = arts[aid], afs[aid], rels[rid], int(ram)
        base = [float(e["engine"] == "llama.cpp"), float(b == "gpu"), ram, art["size"] / 2 ** 30,
                K.bpw_of(art, af), math.log10(art["base_params"]),
                months(art["date"], e["release_date"]) if age else 0.0,
                float(art["base_arch"] in dev_archs)]
        if not extra:
            return base
        causes = {c for c, _ in kg[q].get("all_fail_causes", [])}
        mem = K.mem_estimate(art, af, p, b) / K.budget(ram, b, p)
        er = K.exp_ratio(art, af, p) or 1.0
        return base + [float(c in causes) for c in CAUSES] + [mem, er]

    dev = {x["query"]: x for x in map(json.loads, open(f"{a.labels}/labels_dev.jsonl"))}
    test = {x["query"]: x for x in map(json.loads, open(f"{a.labels}/labels_test.jsonl"))}
    from sklearn.ensemble import GradientBoostingClassifier
    res = dict(frozen_commit=frozen, methods={})
    out_preds = {}
    # learned_facts_noage (added after external review R2): the same, with the artifact-to-release
    # age feature held constant
    for name, extra, age in (("learned_replica", False, True), ("learned_facts", True, True),
                             ("learned_facts_noage", True, False)):
        tr = [q for q in dev if q in kg and q.split("|")[0] in afs]
        clf = GradientBoostingClassifier(n_estimators=300, random_state=4102)
        clf.fit([feat(q, extra, age) for q in tr], [dev[q]["label"] for q in tr])
        qs = [q for q in test if q in kg and q.split("|")[0] in afs]
        yhat = clf.predict([feat(q, extra, age) for q in qs])
        pm = {q: dict(verdict=v) for q, v in zip(qs, yhat)}
        out_preds[name] = pm
        rows = [dict(test[q], pred=pm[q]["verdict"]) for q in qs]
        e = dict(all=scores(rows), all_ci=boot(rows), per_class_f1=per_class_f1([(r["label"], r["pred"]) for r in rows]),
                 paired_kg_minus_this=paired(test, qs, kg, pm))
        for s in sorted({r["stratum"] for r in rows}):
            e[f"stratum_{s}"] = scores([r for r in rows if r["stratum"] == s])["macro_f1"]
        res["methods"][name] = e
        print(name, round(e["all"]["macro_f1"], 3), [round(x, 3) for x in e["all_ci"]],
              {k: round(v, 3) for k, v in e.items() if k.startswith("stratum_")},
              "kg-this", round(e["paired_kg_minus_this"]["diff"], 3),
              [round(x, 3) for x in e["paired_kg_minus_this"]["ci"]])
    # check: the replica must reproduce the archived learned baseline
    arch = P["learned"]
    res["replica_agreement_with_archived_learned"] = sum(
        out_preds["learned_replica"][q]["verdict"] == arch[q]["verdict"] for q in out_preds["learned_replica"]
    ) / len(out_preds["learned_replica"])
    print("replica agreement", res["replica_agreement_with_archived_learned"])
    json.dump(res, open(a.out, "w"), indent=1)
    if a.write_preds:
        # one file, both variants (the no-age predictions archived after external review R3, E3-6)
        with open(f"{a.write_preds}/learned-facts.jsonl", "w") as f:
            for name, method in (("learned_facts", "learned-facts"), ("learned_facts_noage", "learned-facts-noage")):
                for q, v in out_preds[name].items():
                    f.write(json.dumps(dict(query=q, method=method, verdict=v["verdict"])) + "\n")


if __name__ == "__main__":
    main()
