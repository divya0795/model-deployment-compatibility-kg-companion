#!/usr/bin/env python3
"""Labels for every query (artifact, release, backend, device class) from the Studio run records.

Follows study_design.md (Labels, Time split, Label stability). Reads results/runs/*.json, the
artifact sample, releases_built.jsonl and device.json; writes labels.jsonl and a summary.

A query is in the development split iff its base model was first uploaded before T, the pinned
artifact commit is dated before T, and the engine release is dated before T; otherwise test.
Test rows (labels_test.jsonl) are written only after the freeze check passes (kg/freeze.py);
before it, test verdicts are not computed into any output, count or printout.

Usage: make_labels.py --runs RUNS --companion COMP --work WORK --out-dir OUT [--delta 0.10] [--wss-scale 1.0]
"""
import argparse, glob, json, math, os, sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "exec"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kg"))
import label, freeze

T = "2026-01-01"
DEVICES = [8, 16, 24, 36]
GIB = 2 ** 30
SLOT_RANK = {"ref": 0, "q8": 1}


def budget(ram_gb, backend, wss_fraction):
    return wss_fraction * ram_gb * GIB if backend == "gpu" else (ram_gb - 3) * GIB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--companion", required=True)
    ap.add_argument("--work", required=True, help="folder holding releases_built.jsonl and device.json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--delta", type=float, default=0.10)
    ap.add_argument("--wss-scale", type=float, default=1.0, help="sensitivity: f x scale")
    a = ap.parse_args()
    arts = {x["artifact_id"]: x for x in map(json.loads, open(f"{a.companion}/data/artifacts.jsonl"))}
    rels = {r["release_id"]: r for r in map(json.loads, open(f"{a.work}/releases_built.jsonl")) if r.get("usable")}
    dev = json.load(open(f"{a.work}/device.json"))
    f = dev["wss_fraction"] * a.wss_scale
    runs = defaultdict(list)
    for p in glob.glob(f"{a.runs}/*.json"):
        r = json.load(open(p))
        r.update(label.parse_run(r))
        if r["peak_bytes"] is None and r.get("status") == "ok":
            r["peak_bytes"] = r.get("footprint_bytes")
        runs[(r["artifact_id"], r["release_id"], r["backend"])].append(r)

    # reference perplexity per (base, engine family): most bits per weight, newest usable release,
    # CPU backend for llama.cpp and GPU for MLX
    newest = {}
    for rid, r in rels.items():
        if r["engine"] not in newest or r["release_date"] > rels[newest[r["engine"]]]["release_date"]:
            newest[r["engine"]] = rid
    ref = {}
    for (aid, rid, b), rs in runs.items():
        art = arts[aid]
        eng = rels[rid]["engine"]
        if rid != newest[eng] or b != ("cpu" if eng == "llama.cpp" else "gpu"):
            continue
        r0 = next((x for x in rs if x.get("repeat", 0) == 0), None)
        if not r0 or r0["status"] != "ok" or not r0["ppl"] or not math.isfinite(r0["ppl"]):
            continue
        key = (art["base"], eng)
        rank = SLOT_RANK.get(art["slot"], 9)
        if rank < 9 and (key not in ref or rank < ref[key][0]):
            ref[key] = (rank, r0["ppl"], aid)

    newest_ratio = {}
    for (aid, rid, b), rs in runs.items():
        eng = rels[rid]["engine"]
        r0 = next((x for x in rs if x.get("repeat", 0) == 0), None)
        rf = ref.get((arts[aid]["base"], eng))
        if rid == newest[eng] and r0 and r0["status"] == "ok" and rf and r0["ppl"] and math.isfinite(r0["ppl"]):
            newest_ratio[(aid, b)] = r0["ppl"] / rf[1]

    dev_archs = {arts[aid]["base_arch"] for (aid, rid, b) in runs
                 if arts[aid]["base_split"] == "dev" and arts[aid]["date"] < T}
    os.makedirs(a.out_dir, exist_ok=True)
    try:
        frozen = freeze.check()
    except SystemExit as e:
        frozen = None
        print(f"{e}; writing development labels only", file=sys.stderr)
    out = {s: open(f"{a.out_dir}/labels_{s}.jsonl", "w") for s in (("dev", "test") if frozen else ("dev",))}
    counts, stab = defaultdict(int), defaultdict(list)
    for (aid, rid, b), rs in sorted(runs.items()):
        art, rel = arts[aid], rels[rid]
        r0 = next((x for x in rs if x.get("repeat", 0) == 0), None)
        if r0 is None:
            continue
        rf = ref.get((art["base"], rel["engine"]))
        split = "dev" if (art["base_split"] == "dev" and art["date"] < T and rel["release_date"] < T) else "test"
        for ram in DEVICES:
            bud = budget(ram, b, f)
            v = label.verdict(r0, rf[1] if rf else None, bud, a.delta)
            ratio = (r0["ppl"] / rf[1]) if (rf and r0["status"] == "ok" and r0["ppl"] and math.isfinite(r0["ppl"])) else None
            unexpected = bool(v == "DEGRADED" and ratio and (aid, b) in newest_ratio
                              and ratio > 1.10 * newest_ratio[(aid, b)])
            rec = dict(query=f"{aid}|{rid}|{b}|{ram}", artifact_id=aid, release_id=rid, backend=b, device_gb=ram,
                       base=art["base"], arch=art["base_arch"], engine=rel["engine"], fmt=art["format"],
                       split=split, label=v, cause=r0["cause"] if v in ("FAILS", "OOM") and r0["status"] != "ok" else
                       ("oom" if v == "OOM" else ("quantization" if v == "DEGRADED" else None)),
                       cause_detail=r0["cause_detail"], ppl=r0["ppl"], ratio=ratio, peak_bytes=r0["peak_bytes"],
                       budget_bytes=int(bud), unexpected=unexpected, wall_s=r0.get("wall_s"),
                       stratum=("seen" if art["base_arch"] in dev_archs else "novel") + "/" +
                               ("pre" if rel["release_date"] < T else "post"),
                       substituted=rel.get("substituted", False))
            if v is None:
                if split in out:
                    counts[(split, "UNLABELLED")] += 1
                continue
            if split not in out:
                continue  # sealed: no test verdict is counted, printed or written before the freeze
            counts[(split, v)] += 1
            out[split].write(json.dumps(rec) + "\n")
        if len(rs) > 1 and split in out:
            labs = []
            for x in sorted(rs, key=lambda x: x.get("repeat", 0)):
                labs.append(tuple(label.verdict(x, rf[1] if rf else None, budget(ram, b, f), a.delta) for ram in DEVICES))
            stab[rel["engine"]].append(len(set(labs)) == 1)
    summary = dict(wss_fraction=f, delta=a.delta, references=len(ref),
                   counts={f"{s}/{v}": n for (s, v), n in sorted(counts.items())},
                   stability={e: dict(n=len(v), identical=sum(v)) for e, v in stab.items()})
    json.dump(summary, open(f"{a.out_dir}/labels_summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
