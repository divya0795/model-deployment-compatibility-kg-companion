#!/usr/bin/env python3
"""Static facts about each sampled engine release, read from its source (no build, no run).

llama.cpp (git tag)            mlx-lm (PyPI wheel) + mlx core (PyPI wheel stubs)
  arch_named   LLM_ARCH_NAMES     model_type   mlx_lm/models/<name>.py + MODEL_REMAPPING keys
  arch_built   `case LLM_ARCH_X`  quant_mode   modes named in mlx/core/__init__.pyi quantize()
  pre          tokenizer_pre ==   quant_bits   bits listed in the quantize() docstring
  type         ggml_type enum
  metal_type   kernel_mul_m[mv]_<t>_f32 in Metal sources
  cpu_type     CPU type_traits entries with vec_dot
  gguf_version GGUF_VERSION; gguf_v1_rejected; warns_missing_pre (missing tokenizer.ggml.pre warning)
  doc_model    README "Supported models" list items

Output: one JSON line per release in --out (facts as sorted lists), plus the extractor version.
A fact kind that the extractor cannot find in a release is recorded under "missing" rather than
silently empty, so breakage of the extractor on later layouts is measurable (RQ4).
Usage: collect_engines.py --releases companion/data/releases.csv --llama-repo PATH
                          --cache DIR --out companion/data/engine_facts.jsonl
"""
import argparse, csv, io, json, re, subprocess, sys, time, urllib.request, zipfile

EXTRACTOR_VERSION = "4"


def git(repo, *args):
    r = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def tree_files(repo, tag):
    out = git(repo, "ls-tree", "-r", "--name-only", f"refs/tags/{tag}") or ""
    return out.splitlines()


def show(repo, tag, path):
    return git(repo, "show", f"refs/tags/{tag}:{path}")


def readme_models(text):
    """Items of the README's supported-model list (link text or bullet text)."""
    if not text:
        return None
    m = re.search(r"^#+\s*Text-only\s*$(.*?)(?=^#+\s|</details>|\Z)", text, re.M | re.S | re.I)
    if not m:
        m = re.search(r"^#+\s*(Supported models|Models)\b.*?$(.*?)(?=^#+\s|\Z)", text, re.M | re.S | re.I)
    if not m:
        m = re.search(r"^\*\*Supported models:?\*\*(.*?)(?=^\*\*|^#+\s|\Z)", text, re.M | re.S | re.I)
    if not m:
        return None
    body = m.group(m.lastindex)
    items = []
    for line in body.splitlines():
        lm = re.match(r"\s*[-*]\s*(\[[ xX]\]\s*)?(.*)", line)
        if not lm or not lm.group(2).strip():
            continue
        txt = lm.group(2)
        links = re.findall(r"\[([^\]]+)\]\([^)]*\)", txt)
        name = links[0] if links else re.sub(r"<[^>]+>", "", txt)
        name = re.sub(r"[^\w .+\-/]", "", name).strip()
        if name and not name.lower().startswith(("see ", "multimodal", "bindings", "ui")):
            items.append(name)
    return sorted(set(items)) or None


BUILDER = re.compile(r"llm\.build_[a-z0-9_]+\(|make_unique<llm_build_|new\s+llama_model_[a-z0-9_]+\(")


def builder_switches(text):
    """Bodies of `switch (...arch)` blocks that construct a model graph or model class.
    Covers the three layouts seen in 2024-2026: `result = llm.build_x()`,
    `llm = std::make_unique<llm_build_x>(...)` and `return new llama_model_x(params)`."""
    out = []
    for m in re.finditer(r"switch\s*\(\s*[\w.>-]*arch\s*\)\s*\{", text):
        i, depth = m.end(), 1
        while i < len(text) and depth:
            c = text[i]
            depth += (c == "{") - (c == "}")
            i += 1
        body = text[m.end():i]
        if BUILDER.search(body):
            out.append(body)
    return out


def llama_facts(repo, tag):
    files = tree_files(repo, tag)
    src = [f for f in files if re.match(r"(src/[^/]+|src/models/[^/]+|llama)\.(cpp|h)$", f)
           or re.match(r"src/.*\.(cpp|h)$", f)]
    texts = {f: show(repo, tag, f) or "" for f in src}
    allsrc = "\n".join(texts.values())
    facts, missing = {}, []

    names = re.findall(r'\{\s*LLM_ARCH_([A-Z0-9_]+)\s*,\s*"([^"]+)"\s*\}', allsrc)
    enum2name = {e: n for e, n in names if n != "(unknown)"}
    facts["arch_named"] = sorted(set(enum2name.values()))
    built = set()
    for blk in builder_switches(allsrc):
        built |= set(re.findall(r"case\s+LLM_ARCH_([A-Z0-9_]+)\s*:", blk))
    facts["arch_built"] = sorted({enum2name[e] for e in built if e in enum2name})
    facts["pre"] = sorted(set(re.findall(r'tokenizer_pre\s*==\s*"([^"]+)"', allsrc)))

    gh = show(repo, tag, "ggml/include/ggml.h") or ""
    types = re.findall(r"^\s*GGML_TYPE_([A-Z0-9_]+)\s*=\s*(\d+)", gh, re.M)
    facts["type"] = sorted({t for t, _ in types if t != "COUNT"})
    facts["type_id"] = {t: int(i) for t, i in types if t != "COUNT"}

    metal = [f for f in files if f.endswith(".metal") or re.search(r"ggml-metal.*\.(m|cpp)$", f)]
    mtxt = "\n".join(show(repo, tag, f) or "" for f in metal)
    mt = set(re.findall(r"kernel_mul_m[mv]_([A-Za-z0-9_]+?)_f32", mtxt))  # K-quants: q4_K
    facts["metal_type"] = sorted(t.upper() for t in mt if t.upper() in facts["type"])

    cpu_files = [f for f in files if re.search(r"ggml/src/(ggml\.c|ggml-cpu/ggml-cpu\.c|ggml-cpu/ggml-cpu\.cpp)$", f)]
    ctxt = "\n".join(show(repo, tag, f) or "" for f in cpu_files)
    cpu = set()
    # entries start a line ("[GGML_TYPE_F32] = {"); the array declaration "...[GGML_TYPE_COUNT] = {" does not
    for m in re.finditer(r"^[ \t]*\[GGML_TYPE_([A-Z0-9_]+)\][ \t]*=[ \t]*\{([^{}]*)\}", ctxt, re.M):
        if "vec_dot" in m.group(2) and m.group(1) != "COUNT":
            cpu.add(m.group(1))
    facts["cpu_type"] = sorted(cpu)

    gguf_txt = (show(repo, tag, "ggml/include/gguf.h") or "") + gh + \
               (show(repo, tag, "ggml/src/gguf.cpp") or "") + (show(repo, tag, "ggml/src/ggml.c") or "")
    v = re.search(r"#define\s+GGUF_VERSION\s+(\d+)", gguf_txt)
    facts["gguf_version"] = int(v.group(1)) if v else None
    facts["gguf_v1_rejected"] = bool(re.search(r"GGUFv1 is no longer supported", gguf_txt))
    facts["doc_model"] = readme_models(show(repo, tag, "README.md"))
    facts["warns_missing_pre"] = "GENERATION QUALITY WILL BE DEGRADED" in allsrc

    for k in ("arch_named", "arch_built", "pre", "type", "metal_type", "cpu_type"):
        if not facts[k]:
            missing.append(k)
    if facts["gguf_version"] is None:
        missing.append("gguf_version")
    if facts["doc_model"] is None:
        missing.append("doc_model")
    return facts, missing


def fetch(url, path):
    import os
    if not os.path.exists(path):
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=120) as r, open(path + ".part", "wb") as f:
                    f.write(r.read())
                os.replace(path + ".part", path)
                break
            except Exception:
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"download failed: {url}")
    return path


def wheel(pkg, version, cache, prefer_tag=None):
    import os
    with urllib.request.urlopen(f"https://pypi.org/pypi/{pkg}/{version}/json", timeout=60) as r:
        d = json.load(r)
    whl = [u for u in d["urls"] if u["filename"].endswith(".whl")]
    if prefer_tag:
        pref = [u for u in whl if prefer_tag in u["filename"]]
        whl = pref or whl
    # a macOS arm64 wheel (stubs and metallib are identical across Python tags)
    whl = [u for u in whl if ("macosx" in u["filename"] and "arm64" in u["filename"])
           or "none-any" in u["filename"]]
    if not whl:
        return None, None
    u = sorted(whl, key=lambda u: u["filename"])[-1]
    os.makedirs(cache, exist_ok=True)
    return fetch(u["url"], f"{cache}/{u['filename']}"), u["filename"]


def mlx_facts(lm_version, core_version, cache):
    facts, missing = {}, []
    p, _ = wheel("mlx-lm", lm_version, cache)
    z = zipfile.ZipFile(p)
    names = z.namelist()
    mods = sorted({re.match(r"mlx_lm/models/([A-Za-z0-9_]+)\.py$", n).group(1) for n in names
                   if re.match(r"mlx_lm/models/([A-Za-z0-9_]+)\.py$", n)})
    helpers = {"__init__", "base", "cache", "rope_utils", "switch_layers", "activations",
               "pipeline", "ssm", "gated_delta", "bitlinear_layers", "mla", "su_rope",
               "recurrent_gemma_utils", "kernels", "lora", "llama4_text"}
    model_types = set(m for m in mods if m not in helpers)
    utils = "\n".join(z.read(n).decode("utf8", "ignore") for n in names
                      if re.match(r"mlx_lm/(utils|tuner/utils)\.py$", n))
    rem = re.search(r"MODEL_REMAPPING\s*=\s*\{(.*?)\}", utils, re.S)
    remap = dict(re.findall(r'"([^"]+)"\s*:\s*"([^"]+)"', rem.group(1))) if rem else {}
    facts["model_type"] = sorted(model_types | {k for k, v in remap.items() if v in model_types})
    facts["remap"] = remap
    # weight-file name patterns the loader globs for (e.g. 0.15 also accepted weight*.safetensors)
    facts["weight_globs"] = sorted(g for g in set(re.findall(r'glob\.glob\(\s*str\(\s*model_path\s*/\s*"([^"]+)"', utils)) if g.endswith(".safetensors"))
    readme = next((z.read(n).decode("utf8", "ignore") for n in names if n.endswith("METADATA")), "")
    facts["doc_model"] = facts["model_type"]  # mlx-lm's README points to the models directory

    p, _ = wheel("mlx", core_version, cache)
    z = zipfile.ZipFile(p)
    lib = next((n for n in z.namelist() if n.endswith(".metallib")), None)
    lib_src = "mlx"
    if lib is None:  # from mlx 0.26.5 the Metal library ships in the mlx-metal wheel
        try:
            pm, _ = wheel("mlx-metal", core_version, cache)
        except Exception:
            pm = None
        if pm:
            zm = zipfile.ZipFile(pm)
            lib = next((n for n in zm.namelist() if n.endswith(".metallib")), None)
            libbytes = zm.read(lib) if lib else b""
            lib_src = "mlx-metal"
        else:
            libbytes = b""
    else:
        libbytes = z.read(lib)
    kern = set()
    for m in re.finditer(rb"([A-Za-z0-9_]{0,16}?)q(?:mv|mm|vm)[a-z_]*?_(?:float16_t|bfloat16_t|float16|bfloat16|float)"
                         rb"_gs_(\d+)_b_(\d+)(?!\d)", libbytes):
        mm = re.search(rb"(affine|mxfp\d+|nvfp\d+)_$", m.group(1))
        mode = mm.group(1).decode() if mm else "affine"
        kern.add(f"{mode}:{int(m.group(2))}:{int(m.group(3))}")
    facts["gpu_quant"] = sorted(kern)
    facts["gpu_quant_source"] = lib_src if kern else None
    stub = next((z.read(n).decode("utf8", "ignore") for n in z.namelist()
                 if n.endswith("mlx/core/__init__.pyi")), "")
    q = re.search(r"def quantize\((.*?)(?=\ndef )", stub, re.S)
    qtxt = q.group(0) if q else ""
    modes = set(re.findall(r'``"([a-z0-9]+)"``', qtxt)) | ({"affine"} if qtxt else set())
    modes = {m for m in modes if re.fullmatch(r"affine|mxfp\d+|nvfp\d+", m)}
    facts["quant_mode"] = sorted(m for m in modes if re.fullmatch(r"affine|[mn][xv]fp\d+|[a-z]+fp\d+", m))
    if not qtxt and kern:  # no stubs shipped (mlx <= 0.15): modes from kernel names
        facts["quant_mode"] = sorted({k.split(":")[0] for k in kern})
        facts["quant_mode_source"] = "metallib"
    else:
        facts["quant_mode_source"] = "stub"
    facts["core_stub_found"] = bool(stub)
    for k in ("model_type", "quant_mode", "gpu_quant", "weight_globs"):
        if not facts[k]:
            missing.append(k)
    return facts, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--releases", required=True)
    ap.add_argument("--llama-repo", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.releases)))
    with open(a.out, "w") as out:
        for r in rows:
            t0 = time.process_time(); w0 = time.time()
            if r["engine"] == "llama.cpp":
                facts, missing = llama_facts(a.llama_repo, r["release"])
                rid = f"llama.cpp@{r['release']}"
            else:
                facts, missing = mlx_facts(r["release"], r["mlx_core"], a.cache)
                rid = f"mlx-lm@{r['release']}+mlx@{r['mlx_core']}"
            rec = dict(release_id=rid, **r, extractor_version=EXTRACTOR_VERSION, facts=facts,
                       missing=missing, cpu_s=round(time.process_time() - t0, 3),
                       wall_s=round(time.time() - w0, 3))
            out.write(json.dumps(rec, sort_keys=True) + "\n")
            sizes = {k: len(v) for k, v in facts.items() if isinstance(v, list)}
            print(rid, r["split"], sizes, "missing:", missing, file=sys.stderr)


if __name__ == "__main__":
    main()
