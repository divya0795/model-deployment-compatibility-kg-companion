#!/usr/bin/env python3
"""Build the compatibility knowledge graph and derive a verdict + explanation per query.

Inputs (companion/data): engine_facts.jsonl, artifacts.jsonl, artifact_facts.jsonl,
issue_facts.jsonl (optional), and kg/params.json (rule parameters + enabled candidate rules,
fitted by calibrate.py on development outcomes; defaults before calibration).
Output: predictions.jsonl, one record per query: verdict, firing rule, cause, premises (with
sources), and the method name (ablations drop fact kinds via --drop).

Usage: build_kg.py --data companion/data --params companion/kg/params.json --out PRED.jsonl
                   [--drop issues,pre,types,kernels,files,mem,quant] [--releases-built FILE]
"""
import argparse, json, math, os, re, sys, time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
import datalog

DEVICES = [8, 16, 24, 36]
CTX = 2048
_MEM0 = dict(w_weights=1.0, w_kv=1.0, c_vocab=1.0, c0=3.0e8)
DEFAULT_PARAMS = dict(mem=dict(gpu=dict(_MEM0), cpu=dict(_MEM0)), wss_fraction=0.75,
                      quant_model=None, enabled=[])
CANDIDATES = ["c_metal_kernel", "c_cpu_kernel", "i_fails", "i_degraded", "d_pre_missing"]
RULE_OF = dict(c_metal_kernel="C_metal_kernel", c_cpu_kernel="C_cpu_kernel", i_fails="I_fails",
               i_degraded="I_degraded", d_pre_missing="D_pre_missing")
REPACK = re.compile(r"_\d_\d$")  # Q4_0_4_4-style CPU repack types


def load_jsonl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def newest_type_names(engines):
    ll = [e for e in engines if e["engine"] == "llama.cpp"]
    ll.sort(key=lambda e: e["release_date"])
    names = {}
    for e in ll:  # later releases override; ids are append-only in ggml.h
        for n, i in e["facts"]["type_id"].items():
            names[i] = n
    return names


def mlx_quant_keys(q):
    """(mode, group size, bits) keys present in an MLX quantization block, incl. per-layer overrides."""
    if not q or "bits" not in q:
        return set()
    mode = q.get("mode", "affine")
    keys = {(mode, int(q.get("group_size") or 64), int(q["bits"]))}
    for k, v in q.items():
        if isinstance(v, dict) and "bits" in v:
            keys.add((v.get("mode", mode), int(v.get("group_size") or q.get("group_size") or 64), int(v["bits"])))
    return keys


def quant_aliases(art, af, ttypes=()):
    """Names an issue may use for this artifact's quantization (upper case for GGUF, lower for MLX)."""
    if art["format"] == "gguf":
        return {art["quant"].upper()} | {t.upper() for t in ttypes}
    out = set()
    for m, g, b in mlx_quant_keys(af["facts"].get("quantization")):
        out |= {m, f"{b}bit", f"{m}:{g}:{b}"}
    return out or {"bf16"}


def bpw_of(art, af):
    f = af["facts"]
    if art["format"] == "gguf":
        return art["size"] * 8 / max(f["tensor_params"], 1)
    q = f.get("quantization")
    if not q or "bits" not in q:
        return 16.0
    mode = q.get("mode", "affine")
    gs = int(q.get("group_size") or 64)
    b = int(q["bits"])
    return b + (32.0 / gs if mode == "affine" else 8.0 / gs)


def shape_of(art, af):
    """(layers, kv heads, head dim, vocab) for the KV-cache and logits estimate."""
    f = af["facts"]
    if art["format"] == "gguf":
        kv = f["kv"]
        a = kv.get("general.architecture", "")
        g = lambda k, d=None: kv.get(f"{a}.{k}", d)
        L, nh = g("block_count"), g("attention.head_count")
        nkv = g("attention.head_count_kv", nh)
        hd = g("attention.key_length") or ((g("embedding_length") or 0) // (nh or 1) if nh else None)
        V = kv.get("vocab_n") or g("vocab_size")
    else:
        c = f["config"]
        L, nh = c.get("num_hidden_layers"), c.get("num_attention_heads")
        nkv = c.get("num_key_value_heads") or nh
        hd = c.get("head_dim") or ((c.get("hidden_size") or 0) // (nh or 1) if nh else None)
        V = c.get("vocab_size")
    return L, nkv, hd, V


def mem_parts(art, af):
    """(file bytes, KV-cache bytes at 2,048 tokens in fp16, logits bytes for a 512-token batch)."""
    L, nkv, hd, V = shape_of(art, af)
    ok = all(isinstance(x, (int, float)) and x for x in (L, nkv, hd))
    kvb = 2 * L * nkv * hd * CTX * 2 if ok else 0
    return art["size"], kvb, (V or 0) * 512 * 4


def mem_estimate(art, af, p, backend):
    c = p["mem"][backend]
    w, kv, vb = mem_parts(art, af)
    return c["w_weights"] * w + c["w_kv"] * kv + c["c_vocab"] * vb + c["c0"]


def budget(ram, backend, p):
    return p["wss_fraction"] * ram * 2 ** 30 if backend == "gpu" else (ram - 3) * 2 ** 30


def exp_ratio(art, af, p):
    m = p.get("quant_model")
    if not m:
        return None
    bpw = bpw_of(art, af)
    if bpw >= 15.5:
        return 1.0
    lp = math.log10(max(art["base_params"], 1e7))
    z = m["b0"] + m["b_bpw"] * bpw + m["b_lp"] * lp + m.get("b_mlx", 0.0) * (art["format"] == "mlx")
    return 1.0 + math.exp(z)


def build_facts(db, engines, arts, afs, issues, p, drop):
    tnames = newest_type_names(engines)
    for e in engines:
        E, f = e["release_id"], e["facts"]
        db.add("release", (E, e["engine"], e["release_date"]), "releases.csv")
        if e["engine"] == "llama.cpp":
            src = f"llama.cpp {e['release']} source tree"
            for x in f["arch_built"]:
                db.add("built", (E, x), f"{src}: graph builder for '{x}'")
            # An ablation removes a fact kind's knowledge, so its rules must see "supported": the
            # dropped kind is replaced by every value any release knows (as for types, files and MLX
            # kernels). Fixed 2026-12-25 after the freeze: pre and llama.cpp kernels had dropped
            # the facts without the replacement, so their negated premises held for every query.
            if "pre" not in drop:
                for x in f["pre"]:
                    db.add("pre_known", (E, x), f"{src}: tokenizer_pre == \"{x}\"")
            else:
                known = {x for ee in engines if ee["engine"] == "llama.cpp" for x in ee["facts"]["pre"]}
                known |= {x["facts"]["kv"]["tokenizer.ggml.pre"] for x in afs
                          if (x.get("facts") or {}).get("kv", {}).get("tokenizer.ggml.pre") is not None}
                for x in known:
                    db.add("pre_known", (E, x), "pre-tokenizers dropped (ablation)")
            if "types" not in drop:
                for x in f["type"]:
                    db.add("type_known", (E, x), f"{src}: ggml_type GGML_TYPE_{x}")
            else:
                for x in tnames.values():
                    db.add("type_known", (E, x), "types dropped (ablation)")
            if "kernels" not in drop:
                for x in f["metal_type"]:
                    db.add("metal_kernel", (E, x), f"{src}: Metal kernel_mul_m*_{x.lower()}_f32")
                for x in f["cpu_type"]:
                    db.add("cpu_kernel", (E, x), f"{src}: CPU type_traits vec_dot for {x}")
            else:
                for x in tnames.values():
                    db.add("metal_kernel", (E, x), "kernels dropped (ablation)")
                    db.add("cpu_kernel", (E, x), "kernels dropped (ablation)")
            if f.get("gguf_version") is not None:
                db.add("gguf_max", (E, f["gguf_version"]), f"{src}: GGUF_VERSION {f['gguf_version']}")
            if f.get("gguf_v1_rejected"):
                db.add("rejects_v1", (E,), f"{src}: 'GGUFv1 is no longer supported'")
            if f.get("warns_missing_pre"):
                db.add("warns_missing_pre", (E,), f"{src}: missing pre-tokenizer warning")
        else:
            src = f"mlx-lm {e['release']} / mlx {e['mlx_core']}"
            for x in f["model_type"]:
                db.add("model_type", (E, x), f"{src}: mlx_lm/models/{f['remap'].get(x, x)}.py")
            if "kernels" not in drop:
                for k in f["gpu_quant"]:
                    db.add("gpu_quant", (E, k), f"{src}: Metal kernel {k} in mlx.metallib")
            else:
                for k in {k for ee in engines if ee["engine"] == "mlx-lm" for k in ee["facts"]["gpu_quant"]}:
                    db.add("gpu_quant", (E, k), "kernels dropped (ablation)")
            for m in f["quant_mode"]:
                db.add("mode_known", (E, m), f"{src}: quantize() mode '{m}'")
            if "files" not in drop:
                for g in f.get("weight_globs", []):
                    db.add("weight_glob", (E, g), f"{src}: load_model glob '{g}'")
            else:
                for g in ("model*.safetensors", "weight*.safetensors", "other"):
                    db.add("weight_glob", (E, g), "files dropped (ablation)")
    for t in tnames.values():
        if REPACK.search(t):
            db.add("cpu_only_type", (t,), "CPU repack layout")
    for name in p.get("enabled", []):
        db.add("enabled", (name,), "calibration (params.json)")
    afi = {x["artifact_id"]: x for x in afs}
    for a in arts:
        A = a["artifact_id"]
        af = afi.get(A)
        if not af or not af.get("facts"):
            continue
        f = af["facts"]
        db.add("fmt", (A, a["format"]), "selection")
        if a["format"] == "gguf":
            kv = f["kv"]
            hs = f"GGUF header of {a['repo']}/{a['files'][0]}"
            db.add("arch", (A, kv.get("general.architecture")), f"{hs}: general.architecture")
            if "tokenizer.ggml.pre" in kv:
                db.add("pre", (A, kv["tokenizer.ggml.pre"]), f"{hs}: tokenizer.ggml.pre")
                db.add("has_pre", (A,), f"{hs}: tokenizer.ggml.pre present")
            if "tokenizer.ggml.model" in kv:
                db.add("tok_model", (A, kv["tokenizer.ggml.model"]), f"{hs}: tokenizer.ggml.model")
            db.add("gguf_ver", (A, f["gguf_version"]), f"{hs}: GGUF version")
            for tid in f["tensor_type_ids"]:
                db.add("ttype", (A, tnames.get(int(tid), f"ID{tid}")), f"{hs}: tensor type id {tid}")
        else:
            hs = f"config.json of {a['repo']}"
            db.add("arch", (A, f["config"].get("model_type")), f"{hs}: model_type")
            for mode, gs, b in mlx_quant_keys(f.get("quantization")):
                db.add("mlx_mode", (A, mode), f"{hs}: quantization mode")
                db.add("mlxq", (A, f"{mode}:{gs}:{b}"), f"{hs}: quantization group_size {gs}, bits {b}")
            names = [n for n in f["files"] if n.endswith(".safetensors")]
            cls = "model*.safetensors" if any(re.match(r"model.*\.safetensors$", n) for n in names) else \
                  "weight*.safetensors" if any(re.match(r"weight.*\.safetensors$", n) for n in names) else "other"
            db.add("weight_class", (A, cls), f"{hs}: weight files {names[:2]}")
    return afi


def issue_hits(q, a, e, issues, p):
    """Validated issue facts whose fields all match the query and whose range covers the release."""
    out = []
    for it in issues:
        if it["engine"] != e["engine"]:
            continue
        if it.get("arch") and it["arch"] != q["arch"]:
            continue
        if it.get("quant") and it["quant"] not in q["quants"]:  # validate_issues.py normalises case
            continue
        if it.get("backend") and it["backend"] != q["backend"]:
            continue
        if not (it.get("arch") or it.get("quant")):
            continue
        d = e["release_date"]
        lo = it["affected_from"]
        hi = it.get("fixed_at") or "9999"
        if lo <= d < hi:
            out.append(it)
    return out


def load_params(path):
    p = json.loads(json.dumps(DEFAULT_PARAMS))
    if path and os.path.exists(path):
        p.update(json.load(open(path)))
    return p


def run_kg(data, p, drop=(), rules_path=None, method="kg"):
    """Evaluate the KG on every query. Returns (records, db, stats)."""
    drop = set(drop)
    rules_path = rules_path or os.path.join(os.path.dirname(__file__), "rules.dl")
    engines = load_jsonl(f"{data}/engine_facts.jsonl")
    arts = load_jsonl(f"{data}/artifacts.jsonl")
    afs = load_jsonl(f"{data}/artifact_facts.jsonl")
    issues = [] if "issues" in drop else [x for x in load_jsonl(f"{data}/issue_facts.jsonl") if x.get("valid")]
    t0 = time.process_time()
    db = datalog.DB()
    afi = build_facts(db, engines, arts, afs, issues, p, drop)
    n_base = sum(len(v) for v in db.facts.values())
    queries = []
    for art in arts:
        af = afi.get(art["artifact_id"])
        if not af or not af.get("facts"):
            continue
        A = art["artifact_id"]
        arch = af["facts"]["kv"].get("general.architecture") if art["format"] == "gguf" else af["facts"]["config"].get("model_type")
        quants = quant_aliases(art, af, [t for (A2, t) in db.facts["ttype"] if A2 == A])
        er = exp_ratio(art, af, p) if "quant" not in drop else None
        if er is not None:
            db.add("exp_ratio", (A, round(er, 4)),
                   f"quantization model: {bpw_of(art, af):.2f} bits/weight, {art['base_params']/1e9:.1f}B params")
        for e in engines:
            if (e["engine"] == "llama.cpp") != (art["format"] == "gguf"):
                continue
            for backend in (("gpu", "cpu") if e["engine"] == "llama.cpp" else ("gpu",)):
                mem = mem_estimate(art, af, p, backend)
                hits = issue_hits(dict(arch=arch, quants=quants, backend=backend), art, e, issues, p)
                for ram in DEVICES:
                    Q = f"{A}|{e['release_id']}|{backend}|{ram}"
                    queries.append(dict(query=Q, artifact_id=A, release_id=e["release_id"],
                                        backend=backend, device_gb=ram))
                    db.add("q", (Q,))
                    db.add("q_artifact", (Q, A))
                    db.add("q_release", (Q, e["release_id"]))
                    db.add("q_backend", (Q, backend))
                    db.add("q_device", (Q, ram))
                    if "mem" not in drop:
                        db.add("mem_est", (Q, round(mem)), f"memory estimate {mem/2**30:.2f} GiB ({backend} coefficients)")
                        db.add("budget", (Q, round(budget(ram, backend, p))), f"device budget {ram} GB {backend}")
                    for it in hits:
                        db.add("issue_hit", (Q, it["issue_id"], it["symptom"]), f"issue {it['url']}")
    rules = datalog.parse_rules(open(rules_path).read())
    datalog.evaluate(db, rules)
    cpu = time.process_time() - t0
    verdict = {Q: v for Q, v in db.facts["verdict"]}
    recs = []
    for q in queries:
        Q = q["query"]
        v = verdict[Q]
        rid, cause, val, prem = None, None, None, []
        if v != "RUNS":
            anyk = db.why[("verdict", (Q, v))][1][0]
            det = db.why[anyk][1][0]
            rid = db.why[det][0]
            cause, val = (("oom", det[1][1]) if det[0] == "oom" else (det[1][1], det[1][2]))
            prem = [dict(pred=pp, args=list(t), source=s) for pp, t, s in datalog.premises(db, *det)
                    if pp not in ("q", "q_artifact", "q_release", "q_backend", "q_device")]
        all_causes = sorted({(f[1], str(f[2])) for f in db.facts["fails"] if f[0] == Q})
        recs.append(dict(q, method=method, verdict=v, rule=rid, cause=cause, value=val, premises=prem,
                         all_fail_causes=all_causes))
    stats = dict(method=method, queries=len(queries), base_facts=n_base,
                 derived=sum(len(v) for v in db.facts.values()) - n_base, rules=len(rules), cpu_s=round(cpu, 2))
    return recs, db, stats


def firings(db):
    """rule id -> set of queries where a FAILS/DEGRADED fact derived by that rule holds."""
    out = defaultdict(set)
    for pred in ("fails", "degraded"):
        for args in db.facts[pred]:
            out[db.why[(pred, tuple(args))][0]].add(args[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--params", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--drop", default="")
    ap.add_argument("--method", default="kg")
    ap.add_argument("--rules", default=None)
    a = ap.parse_args()
    recs, db, stats = run_kg(a.data, load_params(a.params), [x for x in a.drop.split(",") if x], a.rules, a.method)
    with open(a.out, "w") as out:
        for r in recs:
            out.write(json.dumps(r, default=str) + "\n")
    print(json.dumps(stats), file=sys.stderr)


if __name__ == "__main__":
    main()
