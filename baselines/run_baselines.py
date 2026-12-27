#!/usr/bin/env python3
"""Non-LLM baselines (study_design.md, Methods 3, 6, 7, 8). Writes one predictions file per method.

  doclist  - the engine's own documented model list at that release: RUNS if the model is listed,
             else FAILS. mlx-lm documents support as its models/ package, so its list is the set of
             model files. llama.cpp lists model families in README.md by display name; an entry
             matches when its first word (lowercase letters and digits, at least 3 characters)
             occurs in the base model's repo name or in the GGUF architecture string. A release
             whose README has no list uses the last list llama.cpp published.
  learned  - gradient-boosted trees (sklearn defaults, 300 trees, random_state 4102) on query-time
             features, trained on development labels only.
  decide   - DECIDE-style issue graph: a validated pre-T issue fact matching the query's
             architecture or quantization, backend and release range gives its symptom (FAILS
             over DEGRADED); otherwise RUNS. No source-tree facts, no rule composition.
  lookup   - source-tree facts joined on exact keys without rules (architecture built? every
             tensor type known? backend kernel present?) plus a memory calculator (file size +
             fp16 KV cache at 2,048 tokens vs budget).

Usage: run_baselines.py --data companion/data --labels-dev LABELS_DEV --wss-fraction F --out-dir PRED_DIR
"""
import argparse, json, math, os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kg"))
import build_kg as K

T = "2026-01-01"


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def months(d1, d2):
    y1, m1 = map(int, d1[:7].split("-"))
    y2, m2 = map(int, d2[:7].split("-"))
    return (y2 - y1) * 12 + (m2 - m1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--labels-dev", required=True)
    ap.add_argument("--wss-fraction", type=float, required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    arts = {x["artifact_id"]: x for x in K.load_jsonl(f"{a.data}/artifacts.jsonl")}
    afs = {x["artifact_id"]: x for x in K.load_jsonl(f"{a.data}/artifact_facts.jsonl") if x.get("facts")}
    engines = K.load_jsonl(f"{a.data}/engine_facts.jsonl")
    issues = [x for x in K.load_jsonl(f"{a.data}/issue_facts.jsonl") if x.get("valid")]
    tnames = K.newest_type_names(engines)
    dev_archs = {x["base_arch"] for x in arts.values() if x["base_split"] == "dev" and x["date"] < T}
    p = dict(K.DEFAULT_PARAMS, wss_fraction=a.wss_fraction)

    rows = []
    for aid, art in arts.items():
        if aid not in afs:
            continue
        af = afs[aid]["facts"]
        arch = af["kv"].get("general.architecture") if art["format"] == "gguf" else af["config"].get("model_type")
        ttypes = {tnames.get(int(t), f"ID{t}") for t in af.get("tensor_type_ids", [])}
        mlxq = {f"{m}:{g}:{b}" for m, g, b in K.mlx_quant_keys(af.get("quantization"))} if art["format"] == "mlx" else set()
        for e in engines:
            if (e["engine"] == "llama.cpp") != (art["format"] == "gguf"):
                continue
            f = e["facts"]
            for b in (("gpu", "cpu") if e["engine"] == "llama.cpp" else ("gpu",)):
                for ram in K.DEVICES:
                    rows.append(dict(query=f"{aid}|{e['release_id']}|{b}|{ram}", art=art, af=afs[aid], e=e, f=f, b=b,
                                     ram=ram, arch=arch, ttypes=ttypes, mlxq=mlxq))

    def write(method, preds):
        with open(f"{a.out_dir}/{method}.jsonl", "w") as out:
            for q, v, why in preds:
                out.write(json.dumps(dict(query=q, method=method, verdict=v, reason=why)) + "\n")

    # doclist; a llama.cpp release whose README has no model list (the list was removed on
    # 2026-07-30, "readme : refresh (#26280)") uses the last list published before it
    last_doc, carried = {}, {}
    for e in sorted(engines, key=lambda e: e["release_date"]):
        if e["facts"].get("doc_model"):
            last_doc[e["engine"]] = (e["release"], e["facts"]["doc_model"])
        carried[e["release_id"]] = last_doc.get(e["engine"], (None, []))
    preds = []
    for r in rows:
        if r["e"]["engine"] == "mlx-lm":
            remap = r["f"].get("remap", {})
            ok = r["arch"] in r["f"]["doc_model"] or remap.get(r["arch"]) in r["f"]["doc_model"]
            why = f"model_type {r['arch']} {'in' if ok else 'not in'} mlx_lm/models"
        else:
            hay = norm(r["art"]["base"].split("/")[-1]) + " " + norm(r["arch"] or "")
            src, doc = carried[r["e"]["release_id"]]
            keys = [norm(x.split()[0]) for x in doc if x.split()]
            hit = next((k for k in keys if len(k) >= 3 and k in hay), None)
            where = "README" if src == r["e"]["release"] else f"README of {src} (last published list)"
            ok, why = bool(hit), (f"{where} lists '{hit}'" if hit else f"not in the {where} model list")
        preds.append((r["query"], "RUNS" if ok else "FAILS", why))
    write("doclist", preds)

    # lookup + calculator
    preds = []
    for r in rows:
        f, why = r["f"], None
        if r["e"]["engine"] == "llama.cpp":
            if r["arch"] not in f["arch_built"]:
                why = f"architecture {r['arch']} not built"
            elif not r["ttypes"] <= set(f["type"]):
                why = f"tensor types {sorted(r['ttypes'] - set(f['type']))} unknown"
            elif not r["ttypes"] <= set(f["metal_type" if r["b"] == "gpu" else "cpu_type"]):
                why = f"no {r['b']} kernel for {sorted(r['ttypes'] - set(f['metal_type' if r['b'] == 'gpu' else 'cpu_type']))}"
        else:
            arch = f.get("remap", {}).get(r["arch"], r["arch"])
            if r["arch"] not in f["model_type"] and arch not in f["model_type"]:
                why = f"model_type {r['arch']} not supported"
            elif not r["mlxq"] <= set(f["gpu_quant"]):
                why = f"no GPU kernel for {sorted(r['mlxq'] - set(f['gpu_quant']))}"
        if why:
            preds.append((r["query"], "FAILS", why))
            continue
        w, kv, _ = K.mem_parts(r["art"], r["af"])
        need, bud = w + kv, K.budget(r["ram"], r["b"], p)
        preds.append((r["query"], "OOM" if need > bud else "RUNS",
                      f"file + KV cache {need/2**30:.1f} GiB vs budget {bud/2**30:.1f} GiB"))
    write("lookup", preds)

    # DECIDE-style
    preds = []
    for r in rows:
        quants = K.quant_aliases(r["art"], r["af"], r["ttypes"])
        hits = K.issue_hits(dict(arch=r["arch"], quants=quants, backend=r["b"]), r["art"], r["e"], issues, p)
        if hits:
            sym = "fails" if any(h["symptom"] == "fails" for h in hits) else "degraded"
            preds.append((r["query"], "FAILS" if sym == "fails" else "DEGRADED",
                          f"{len(hits)} matching issue(s): {hits[0]['url']}"))
        else:
            preds.append((r["query"], "RUNS", "no matching issue"))
    write("decide", preds)

    # learned
    from sklearn.ensemble import GradientBoostingClassifier

    def feat(r):
        art = r["art"]
        return [float(r["e"]["engine"] == "llama.cpp"), float(r["b"] == "gpu"), r["ram"], art["size"] / 2 ** 30,
                K.bpw_of(art, r["af"]), math.log10(art["base_params"]), months(art["date"], r["e"]["release_date"]),
                float(art["base_arch"] in dev_archs)]
    lab = {x["query"]: x["label"] for x in map(json.loads, open(a.labels_dev))}
    tr = [r for r in rows if r["query"] in lab]
    clf = GradientBoostingClassifier(n_estimators=300, random_state=4102)
    clf.fit([feat(r) for r in tr], [lab[r["query"]] for r in tr])
    yhat = clf.predict([feat(r) for r in rows])
    write("learned", [(r["query"], v, None) for r, v in zip(rows, yhat)])
    print({m: len(rows) for m in ("doclist", "lookup", "decide", "learned")}, "trained on", len(tr))


if __name__ == "__main__":
    main()
