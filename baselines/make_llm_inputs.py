#!/usr/bin/env python3
"""Prompts for the LLM baselines (study_design.md, Methods 4 and 5). No outcome data is read.

Draws the stratified random sample of 1,500 test queries (seed 4102; strata = engine x backend x
architecture seen/novel x release pre/post T, allocated in proportion to stratum size), writes one
prompt per query for LLM direct and one for LLM + RAG (BM25 top 8 over docs.jsonl, restricted to
documents dated on or before the release date, and issues opened before T).

Usage: make_llm_inputs.py --data companion/data --docs docs.jsonl --out llm_inputs.jsonl
"""
import argparse, json, os, random, re, sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kg"))
import build_kg as K

T = "2026-01-01"
N, SEED, TOPK = 1500, 4102, 8

QUESTION = """Will this deployment work? A user runs a perplexity evaluation (2,048-token context) of a
language-model weight file with an inference engine release on an Apple-silicon Mac.

{desc}

Answer with one verdict:
  RUNS     - loads and produces normal output;
  FAILS    - does not load, crashes, errors out, or produces no result;
  OOM      - would need more memory than the device allows (GPU: Metal working-set limit, about
             {wss:.0%} of unified memory; CPU: unified memory minus 3 GB);
  DEGRADED - runs, but perplexity is more than 10% above the same model's highest-precision file.
Return only a JSON object: {{"verdict": "RUNS|FAILS|OOM|DEGRADED", "reason": "<one sentence>"}}"""

RAG = """Documents that may help (model cards, engine documentation and release notes up to this
release, and GitHub issues opened before 2026):
{docs}

"""


def describe(art, af, e, backend, ram):
    f = af["facts"]
    if art["format"] == "gguf":
        kv = f["kv"]
        meta = (f"GGUF file {art['files'][0]} from {art['repo']} (uploaded {art['date']}); general.architecture="
                f"{kv.get('general.architecture')}; quantization {art['quant']}; tokenizer.ggml.pre="
                f"{kv.get('tokenizer.ggml.pre')}; GGUF version {f.get('gguf_version')}")
    else:
        c, q = f["config"], f.get("quantization") or {}
        meta = (f"MLX safetensors repo {art['repo']} (uploaded {art['date']}); model_type={c.get('model_type')}; "
                f"quantization {json.dumps({k: v for k, v in q.items() if not isinstance(v, dict)}) if q else 'none (bf16)'}")
    eng = (f"llama.cpp release {e['release']} ({e['release_date']}), {'Metal GPU, all layers offloaded' if backend == 'gpu' else 'CPU only'}"
           if e["engine"] == "llama.cpp" else
           f"mlx-lm {e['release']} with mlx {e['mlx_core']} ({e['release_date']}), GPU")
    return (f"Model: {art['base']} ({art['base_params']/1e9:.1f}B parameters). {meta}. File size "
            f"{art['size']/2**30:.2f} GiB.\nEngine: {eng}.\nDevice: Mac with {ram} GB unified memory.")


def tok(s):
    return re.findall(r"[a-z0-9_.]+", s.lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--docs", required=True)
    ap.add_argument("--wss-fraction", type=float, default=0.75)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from rank_bm25 import BM25Okapi
    arts = {x["artifact_id"]: x for x in K.load_jsonl(f"{a.data}/artifacts.jsonl")}
    afs = {x["artifact_id"]: x for x in K.load_jsonl(f"{a.data}/artifact_facts.jsonl") if x.get("facts")}
    engines = {e["release_id"]: e for e in K.load_jsonl(f"{a.data}/engine_facts.jsonl")}
    dev_archs = {x["base_arch"] for x in arts.values() if x["base_split"] == "dev" and x["date"] < T}
    strata = defaultdict(list)
    for aid, art in sorted(arts.items()):
        if aid not in afs:
            continue
        for rid, e in sorted(engines.items()):
            if (e["engine"] == "llama.cpp") != (art["format"] == "gguf"):
                continue
            test = not (art["base_split"] == "dev" and art["date"] < T and e["release_date"] < T)
            if not test:
                continue
            for b in (("gpu", "cpu") if e["engine"] == "llama.cpp" else ("gpu",)):
                for ram in K.DEVICES:
                    s = (e["engine"], b, "seen" if art["base_arch"] in dev_archs else "novel",
                         "pre" if e["release_date"] < T else "post")
                    strata[s].append((aid, rid, b, ram))
    total = sum(len(v) for v in strata.values())
    rng = random.Random(SEED)
    sample = []
    for s in sorted(strata):
        k = round(N * len(strata[s]) / total)
        sample += [(s, q) for q in rng.sample(strata[s], min(k, len(strata[s])))]
    docs = [json.loads(l) for l in open(a.docs)]
    bm = BM25Okapi([tok(d["text"]) for d in docs])
    with open(a.out, "w") as out:
        for s, (aid, rid, b, ram) in sample:
            art, e = arts[aid], engines[rid]
            desc = describe(art, afs[aid], e, b, ram)
            scores = bm.get_scores(tok(desc))
            ok = [i for i in range(len(docs)) if docs[i]["date"] <= e["release_date"]
                  and (docs[i]["kind"] != "issue" or docs[i]["date"] < T)]
            top = sorted(ok, key=lambda i: -scores[i])[:TOPK]
            ctx = "\n\n".join(f"[{j+1}] ({docs[i]['kind']}, {docs[i]['source']}, {docs[i]['date']}) {docs[i]['text']}"
                              for j, i in enumerate(top))
            q = QUESTION.format(desc=desc, wss=a.wss_fraction)
            out.write(json.dumps(dict(query=f"{aid}|{rid}|{b}|{ram}", stratum="/".join(s),
                                      direct=q, rag=RAG.format(docs=ctx) + q,
                                      retrieved=[docs[i]["id"] for i in top])) + "\n")
    print(len(sample), "queries;", {"/".join(k): len(v) for k, v in sorted(strata.items())})


if __name__ == "__main__":
    main()
