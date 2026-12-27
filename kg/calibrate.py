#!/usr/bin/env python3
"""Fit the KG's parameters on development outcomes only (study_design.md, KG rules and calibration).

1. Memory model per backend: non-negative least squares of measured peak bytes on
   [file bytes, KV-cache bytes, logits bytes, 1] over development runs that ran.
2. Expected quantization cost: least squares of log(PPL/PPL_ref - 1) on
   [1, bits per weight, log10 params, MLX] over development runs that ran, excluding the
   reference artifacts and ratios <= 1.
3. Candidate rules: enabled iff, on development queries where the rule fires, the labelled verdict
   equals the rule's verdict in >= 80% of cases and it fires on >= 5 development queries.
Writes params.json and calibration_report.json. Reads labels_dev.jsonl only.

Usage: calibrate.py --data companion/data --labels-dev LABELS_DEV --out companion/kg/params.json
"""
import argparse, json, math, os, sys
from collections import defaultdict

import numpy as np
from scipy.optimize import nnls

sys.path.insert(0, os.path.dirname(__file__))
import build_kg as K

PREC, MIN_FIRE = 0.80, 5
RULE_VERDICT = dict(C_metal_kernel="FAILS", C_cpu_kernel="FAILS", I_fails="FAILS",
                    I_degraded="DEGRADED", D_pre_missing="DEGRADED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--labels-dev", required=True)
    ap.add_argument("--wss-fraction", type=float, required=True, help="from device.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    labs = [json.loads(l) for l in open(a.labels_dev)]
    assert all(x["split"] == "dev" for x in labs), "calibration reads development labels only"
    arts = {x["artifact_id"]: x for x in K.load_jsonl(f"{a.data}/artifacts.jsonl")}
    afs = {x["artifact_id"]: x for x in K.load_jsonl(f"{a.data}/artifact_facts.jsonl")}
    p = K.load_params(None)
    p["wss_fraction"] = a.wss_fraction
    report = {}

    # 1. memory, one row per (artifact, release, backend) that ran
    cells = {}
    for x in labs:
        if x["peak_bytes"] and x["ppl"] is not None and x["artifact_id"] in afs:
            cells[(x["artifact_id"], x["release_id"], x["backend"])] = x["peak_bytes"]
    for b in ("gpu", "cpu"):
        rows = [(K.mem_parts(arts[aid], afs[aid]), y) for (aid, rid, bb), y in cells.items() if bb == b]
        if len(rows) < 10:
            report[f"mem_{b}"] = dict(n=len(rows), note="too few rows; defaults kept")
            continue
        X = np.array([[w, kv, vb, 1e9] for (w, kv, vb), _ in rows], float)
        y = np.array([y for _, y in rows], float)
        coef, _ = nnls(X, y)
        pred = X @ coef
        p["mem"][b] = dict(w_weights=coef[0], w_kv=coef[1], c_vocab=coef[2], c0=coef[3] * 1e9)
        report[f"mem_{b}"] = dict(n=len(rows), coef=p["mem"][b],
                                  median_abs_rel_err=float(np.median(np.abs(pred - y) / y)),
                                  under_estimates=int((pred < y).sum()))

    # 2. quantization cost, one row per (artifact, release, backend)
    qrows = {}
    for x in labs:
        art = arts[x["artifact_id"]]
        if x["ratio"] and x["ratio"] > 1 and art["slot"] != "ref" and x["artifact_id"] in afs \
                and x["label"] in ("RUNS", "DEGRADED"):
            qrows[(x["artifact_id"], x["release_id"], x["backend"])] = (art, x["ratio"])
    if len(qrows) >= 10:
        X = np.array([[1.0, K.bpw_of(art, afs[art["artifact_id"]]), math.log10(art["base_params"]),
                       float(art["format"] == "mlx")] for art, _ in qrows.values()])
        y = np.array([math.log(r - 1) for _, r in qrows.values()])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        p["quant_model"] = dict(b0=coef[0], b_bpw=coef[1], b_lp=coef[2], b_mlx=coef[3])
        resid = y - X @ coef
        report["quant_model"] = dict(n=len(qrows), coef=p["quant_model"], resid_sd=float(resid.std()))
    else:
        report["quant_model"] = dict(n=len(qrows), note="too few rows; rule D_quant inactive")

    # 3. candidate rules, evaluated with every candidate switched on
    lab = {x["query"]: x["label"] for x in labs}
    trial = json.loads(json.dumps(p))
    trial["enabled"] = list(K.CANDIDATES)
    _, db, _ = K.run_kg(a.data, trial)
    fired = K.firings(db)
    enabled = []
    for c in K.CANDIDATES:
        rid = K.RULE_OF[c]
        qs = [q for q in fired.get(rid, ()) if q in lab]
        hit = sum(lab[q] == RULE_VERDICT[rid] for q in qs)
        prec = hit / len(qs) if qs else None
        on = len(qs) >= MIN_FIRE and prec is not None and prec >= PREC
        report[f"rule_{rid}"] = dict(fires_dev=len(qs), correct=hit, precision=prec, enabled=on)
        if on:
            enabled.append(c)
    p["enabled"] = enabled
    json.dump(p, open(a.out, "w"), indent=1, default=float)
    json.dump(report, open(os.path.join(os.path.dirname(a.out), "calibration_report.json"), "w"),
              indent=1, default=float)
    print(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
