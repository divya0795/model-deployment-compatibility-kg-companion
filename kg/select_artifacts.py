#!/usr/bin/env python3
"""Select the artifact sample from Hugging Face Hub metadata (study_design.md, "Artifact sample").

Deterministic given the Hub snapshot: no outcome data is read. Steps
 1. candidate GGUF repos from the uploaders below (deep download-ranked listing);
 2. keep repos whose card base_model is an original producer release (its own card has no
    base_model, or one in the same organisation, e.g. instruct -> base), text generation,
    ≤ MAX_PARAMS parameters;
 3. date each base model by its earliest candidate GGUF repo; split dev (< T) / test (≥ T);
 4. per split, rank base models by summed GGUF downloads, at most 2 per GGUF architecture,
    take N_DEV / N_TEST;
 5. per base model choose GGUF files (reference, Q8_0, Q4_K_M, low-bit, exotic) from the
    best-downloaded uploader repo, and MLX repos from mlx-community (reference, 8bit, 4bit, other).
Every chosen file or repo is pinned to its current commit sha; its date is that commit's date.

Usage: select_artifacts.py --out-dir companion/data [--snapshot-note TEXT]
"""
import argparse, json, re, sys, time
from collections import defaultdict
from huggingface_hub import HfApi

UPLOADERS = ["bartowski", "unsloth", "lmstudio-community", "ggml-org"]
CUTOFF = "2026-01-01"
EARLIEST = "2024-04-01"
MAX_PARAMS = 14e9   # study_design.md: <= 14B parameters
MAX_BYTES = 20e9
N_DEV, N_TEST = 20, 25
PER_ARCH = 2
NON_TEXT_ARCH = {"bert", "nomic-bert", "nomic-bert-moe", "jina-bert-v2", "jina-bert-v3", "t5",
                 "t5encoder", "clip", "wavtokenizer-dec", "xlm-roberta", "modern-bert", "neo-bert",
                 "kokoro", "outetts", "llama-embed", "gemma-embedding", "qwen3-embedding"}
TEXT_TAGS = {"text-generation", "image-text-to-text", None}

GGUF_SLOTS = [  # (slot, preference-ordered quant names as they appear in file names)
    ("ref", ["BF16", "F16"]),
    ("q8", ["Q8_0"]),
    ("q4", ["Q4_K_M"]),
    ("low", ["Q2_K", "IQ2_M", "IQ2_XS", "IQ2_XXS"]),
    ("exotic", ["MXFP4_MOE", "MXFP4", "IQ1_S", "IQ1_M", "TQ2_0", "TQ1_0", "IQ4_NL", "Q4_0"]),
]

api = HfApi()


def retry(fn, *a, **k):
    """Retry transient errors and rate limits indefinitely (with a cap on back-off); raise only on
    a definite 'not found / gated / unauthorized' answer, so throttling never changes the sample."""
    wait = 15
    while True:
        try:
            return fn(*a, **k)
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            code = getattr(getattr(e, "response", None), "status_code", None)
            if code in (401, 403, 404) or "RepositoryNotFound" in msg or "GatedRepo" in msg:
                raise
            print(f"  retry after {wait}s ({code}): {msg[:120]}", file=sys.stderr, flush=True)
            time.sleep(wait)
            wait = min(wait * 2, 600)


def quant_of(fname):
    base = re.sub(r"-\d{5}-of-\d{5}", "", fname)
    m = re.search(r"[-._]((?:UD-)?(?:I?Q\d_[A-Z0-9_]+|Q\d_\d|BF16|F16|F32|MXFP4(?:_MOE)?|TQ\d_\d|IQ\d_[A-Z]+))\.gguf$",
                  base, re.I)
    return m.group(1).upper() if m else None


CACHE_PATH = None


def base_info(cache, base):
    if base in cache:
        return cache[base]
    try:
        i = retry(api.model_info, base, expand=["cardData", "createdAt", "pipeline_tag", "config"])
        card = i.card_data or {}
        parent = card.get("base_model") if hasattr(card, "get") else None
        if isinstance(parent, list):
            parent = parent[0] if parent else None
        cache[base] = dict(id=i.id, created=str(i.created_at)[:10], pipeline=i.pipeline_tag,
                           parent=parent, model_type=(i.config or {}).get("model_type"))
    except Exception as e:  # definite not-found / unauthorized only (retry() handles the rest)
        cache[base] = dict(error=f"{type(e).__name__}: {str(e)[:200]}")
    if CACHE_PATH:
        with open(CACHE_PATH, "a") as f:
            f.write(json.dumps({"base": base, "info": cache[base]}) + "\n")
    if len(cache) % 50 == 0:
        print(f"  base lookups {len(cache)}", file=sys.stderr, flush=True)
    return cache[base]


def original(cache, base):
    b = base_info(cache, base)
    if not b or "error" in b:
        return False
    if b["pipeline"] not in TEXT_TAGS:
        return False
    p = b["parent"]
    if not p:
        return True
    if p.split("/")[0] == base.split("/")[0]:
        pb = base_info(cache, p)
        return bool(pb) and "error" not in pb and (not pb["parent"] or pb["parent"].split("/")[0] == base.split("/")[0])
    return False


def file_commits(repo, files):
    """Current commit sha and date for each file (repo-type model)."""
    infos = retry(api.get_paths_info, repo, files, expand=True)
    out = {}
    for x in infos:
        lc = getattr(x, "last_commit", None)
        out[x.path] = dict(size=getattr(x, "size", None),
                           sha=getattr(lc, "oid", None), date=str(getattr(lc, "date", ""))[:10])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--per-uploader", type=int, default=4000)
    a = ap.parse_args()
    log = lambda *x: print(*x, file=sys.stderr, flush=True)

    cands = []
    for u in UPLOADERS:
        ms = retry(lambda: list(api.list_models(author=u, filter="gguf", sort="downloads",
                                                limit=a.per_uploader,
                                                expand=["createdAt", "gguf", "cardData", "downloads"])))
        log(u, len(ms))
        for m in ms:
            g = m.gguf or {}
            card = m.card_data or {}
            base = card.get("base_model") if hasattr(card, "get") else None
            if isinstance(base, list):
                base = base[0] if base else None
            if not base or not g.get("architecture") or not g.get("total"):
                continue
            if g["architecture"] in NON_TEXT_ARCH or g["total"] > MAX_PARAMS:
                continue
            cands.append(dict(repo=m.id, uploader=u, base=base, arch=g["architecture"],
                              params=g["total"], created=str(m.created_at)[:10],
                              downloads=m.downloads or 0))
    log("candidates", len(cands))

    by_base = defaultdict(list)
    for c in cands:
        by_base[c["base"]].append(c)
    global CACHE_PATH
    import os
    CACHE_PATH = os.path.expanduser("~/idea4102-cache/hub_base_cache.jsonl")
    bcache, bases = {}, []
    import os
    if os.path.exists(CACHE_PATH):
        for l in open(CACHE_PATH):
            d = json.loads(l)
            bcache[d["base"]] = d["info"]
    for base, cs in by_base.items():
        first = min(c["created"] for c in cs)
        if first < EARLIEST:
            continue
        if not original(bcache, base):
            continue
        cs.sort(key=lambda c: -c["downloads"])
        bases.append(dict(base=base, arch=cs[0]["arch"], params=cs[0]["params"], first=first,
                          downloads=sum(c["downloads"] for c in cs), repos=cs,
                          split="dev" if first < CUTOFF else "test"))
    log("original bases", len(bases))

    chosen = []
    for split, n in (("dev", N_DEV), ("test", N_TEST)):
        pool = sorted([b for b in bases if b["split"] == split], key=lambda b: -b["downloads"])
        per = defaultdict(int)
        for b in pool:
            if len([c for c in chosen if c["split"] == split]) >= n:
                break
            if per[b["arch"]] >= PER_ARCH:
                continue
            arts = gguf_artifacts(b) + mlx_artifacts(b)
            if not any(x["format"] == "gguf" for x in arts):
                continue
            per[b["arch"]] += 1
            b["artifacts"] = arts
            chosen.append(b)
            log(split, b["base"], b["arch"], b["first"], len(arts))

    arts = []
    for b in chosen:
        for x in b["artifacts"]:
            arts.append(dict(base=b["base"], base_arch=b["arch"], base_params=b["params"],
                             base_first=b["first"], base_split=b["split"], **x))
    with open(f"{a.out_dir}/artifacts.jsonl", "w") as f:
        for x in arts:
            f.write(json.dumps(x, sort_keys=True) + "\n")
    with open(f"{a.out_dir}/base_models.json", "w") as f:
        json.dump([{k: v for k, v in b.items() if k not in ("repos", "artifacts")} for b in chosen],
                  f, indent=1, sort_keys=True)
    log("artifacts", len(arts), "gguf", sum(x["format"] == "gguf" for x in arts))


def gguf_artifacts(b):
    for c in b["repos"]:
        try:
            files = [s.rfilename for s in retry(api.model_info, c["repo"], files_metadata=False).siblings]
        except Exception:
            continue
        ggufs = [f for f in files if f.endswith(".gguf") and "mmproj" not in f.lower()]
        byq = defaultdict(list)
        for f in ggufs:
            q = quant_of(f.split("/")[-1])
            if q:
                byq[q.replace("UD-", "")].append(f)
        picks = []
        for slot, prefs in GGUF_SLOTS:
            for q in prefs:
                if q in byq:
                    picks.append((slot, q, sorted(byq[q])))
                    break
        if not any(p[0] == "q4" for p in picks):
            continue
        info = file_commits(c["repo"], [f for p in picks for f in p[2]])
        out = []
        for slot, q, fs in picks:
            size = sum((info.get(f) or {}).get("size") or 0 for f in fs)
            if not size or size > MAX_BYTES:
                continue
            last = max(fs, key=lambda f: (info.get(f) or {}).get("date", ""))
            out.append(dict(format="gguf", slot=slot, quant=q, repo=c["repo"], uploader=c["uploader"],
                            files=fs, size=size, sha=info[last]["sha"], date=info[last]["date"],
                            artifact_id=f"{c['repo']}/{fs[0]}@{(info[last]['sha'] or '')[:10]}"))
        if any(x["slot"] == "q4" for x in out):
            return out
    return []


def mlx_quant(cfg):
    q = (cfg or {}).get("quantization") or (cfg or {}).get("quantization_config") or {}
    if not q or "bits" not in q:
        return dict(mode="none", bits=16, group_size=None)
    return dict(mode=q.get("mode", "affine"), bits=q.get("bits"), group_size=q.get("group_size"))


def mlx_artifacts(b):
    name = b["base"].split("/")[1]
    try:
        ms = retry(lambda: list(api.list_models(author="mlx-community", search=name, limit=60,
                                                expand=["createdAt", "cardData", "config",
                                                        "downloads", "safetensors"])))
    except Exception:
        return []
    cands = []
    for m in ms:
        card = m.card_data or {}
        base = card.get("base_model") if hasattr(card, "get") else None
        if isinstance(base, list):
            base = base[0] if base else None
        stem = re.sub(r"-(\d+bit|bf16|fp16|mxfp4|nvfp4|mxfp8|DWQ.*|[0-9.]+bpw|.*-?dwq.*)$", "",
                      m.id.split("/")[1], flags=re.I)
        if base != b["base"] and stem.lower() != name.lower():
            continue
        st = m.safetensors
        total = None
        if st is not None:
            total = getattr(st, "total", None)
        q = mlx_quant(m.config)
        cands.append(dict(repo=m.id, q=q, downloads=m.downloads or 0, created=str(m.created_at)[:10],
                          params=total, tag=m.id.split("/")[1][len(stem):].strip("-").lower()))
    picks, used = [], set()

    def take(slot, pred):
        cs = sorted([c for c in cands if pred(c) and c["repo"] not in used], key=lambda c: -c["downloads"])
        if cs:
            used.add(cs[0]["repo"])
            picks.append((slot, cs[0]))

    take("ref", lambda c: c["q"]["mode"] == "none")
    take("q8", lambda c: c["q"]["mode"] == "affine" and c["q"]["bits"] == 8)
    take("q4", lambda c: c["q"]["mode"] == "affine" and c["q"]["bits"] == 4 and "dwq" not in c["tag"])
    take("exotic", lambda c: c["q"]["mode"] in ("mxfp4", "nvfp4", "mxfp8")
         or c["q"]["bits"] in (2, 3, 5, 6) or "dwq" in c["tag"])
    out = []
    for slot, c in picks:
        try:
            info = retry(api.model_info, c["repo"], files_metadata=True)
        except Exception:
            continue
        size = sum((s.size or 0) for s in info.siblings if s.rfilename.endswith(".safetensors"))
        if not size or size > MAX_BYTES:
            continue
        out.append(dict(format="mlx", slot=slot, quant=f"{c['q']['mode']}:{c['q']['bits']}:{c['q']['group_size']}",
                        repo=c["repo"], uploader="mlx-community", files=[], size=size, sha=info.sha,
                        date=str(info.last_modified)[:10], tag=c["tag"],
                        artifact_id=f"{c['repo']}@{(info.sha or '')[:10]}"))
    return out


if __name__ == "__main__":
    main()
