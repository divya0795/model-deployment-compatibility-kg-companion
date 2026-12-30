"""Parse loader logs pasted into issues (contract_study_design.md, B2). One observation per issue: the first metadata dump.
parse(text) -> dict(needs, build, hash, outcome, error, backend) or None when there is no dump."""
import re

DUMP = re.compile(r"loaded meta data with \d+ key-value pairs")
KV = re.compile(r"- kv\s+\d+:\s+(\S+)\s+(\S+)\s*=[ \t]*(.*)")
TYPE = re.compile(r"- type\s+([a-z0-9_]+):\s*\d+ tensors", re.I)
# build lines printed by the program that loaded the file; the number may be wrong (shallow clones print 1), the hash is not
RUNTIME = re.compile(r"\bbuild\s*[:=]\s*b?(\d{1,5})\s*\(\s*([0-9a-f]{7,40})\s*\)|\"build\"\s*:\s*\"?(\d{1,5})\"?\s*,\s*\"commit\"\s*:\s*\"([0-9a-f]{7,40})|"
                     r"\bbuild_info\s*[:=]\s*\"?b(\d{1,5})-([0-9a-f]{7,40})", re.I)
STATED = re.compile(r"\bversion\s*[:=]\s*b?(\d{1,5})\s*\(\s*([0-9a-f]{7,40})|\bb(\d{4,5})-([0-9a-f]{7,40})\b", re.I)
NOHASH = [re.compile(r"\bbuild\s*[:=]\s*b?(\d{4,5})\b", re.I), re.compile(r"\bversion\s*[:=]?\s*b(\d{4,5})\b", re.I), re.compile(r"\bb(\d{4,5})\b")]
CONTRACT = [("arch", re.compile(r"unknown (?:model )?architecture:? *'?\"?([^'\"\n]*)", re.I)),
            ("pre", re.compile(r"unknown pre-tokenizer type:? *'?([^'\n]*)", re.I)),
            ("tokenizer", re.compile(r"error[^\n]*unknown tokenizer:? *'?([^'\n]*)", re.I)),
            ("type", re.compile(r"(?:has invalid ggml type|invalid ggml type|tensor '[^']*' has invalid type) *([^\n]*)", re.I)),
            ("gguf_version", re.compile(r"(?:GGUFv1 is no longer supported|only supports up to version|bad GGUF version|unsupported file version)([^\n]*)", re.I))]
FAIL = re.compile(r"error loading model[^\n]*|failed to load model[^\n]*|unable to load model[^\n]*|missing tensor[^\n]*|key not found in model[^\n]*", re.I)
LOADED = re.compile(r"llama_new_context_with_model:|llama_context:|llama_init_from_model:|llama_print_timings:|llama_perf_|llama_kv_cache|"
                    r"server is listening|server listening|all slots are idle|warming up the model|main: model loaded|srv  update_slots|slot launch|"
                    r"slot update_slots|sampler chain:|generate: n_ctx", re.I)
BACKEND = [("cuda", r"CUDA\d|ggml_cuda|using CUDA|cublas"), ("metal", r"ggml_metal|Metal"), ("vulkan", r"vulkan"), ("rocm", r"rocm|hip\b"),
           ("sycl", r"sycl")]
SPECIAL = {"kv-overrides"}


def parse(text):
    text = re.sub(r"[ \t]{3,}(?=(?:llama_\w+|llm_\w+|print_info|load_\w+):)", "\n", text.replace("\r", "").replace("llama_model_loader:", "\nllama_model_loader:"))   # pasted without line breaks
    ds = [m.start() for m in DUMP.finditer(text)]
    # the first dump of a language model (projector files load through another path), up to the next dump
    segs = [(a, text[a:b]) for a, b in zip(ds, ds[1:] + [len(text)])]
    segs = [(a, s) for a, s in segs if not re.search(r"general\.architecture\s+str\s*=\s*clip\b|general\.type\s+str\s*=\s*(?:mmproj|adapter)", s)]
    if not segs:
        return None
    start, seg = segs[0]
    kv = {}
    for k, t, v in KV.findall(seg):
        kv.setdefault(k, v.strip())
    if "general.architecture" not in kv:
        return None
    m = re.search(r"\(version GGUF V(\d)", seg)
    needs = dict(arch=kv["general.architecture"], tok=kv.get("tokenizer.ggml.model"), pre=kv.get("tokenizer.ggml.pre"),
                 types=sorted({re.sub(r"(?<=_\d)X(?=\d)", "_", t.upper()) for t in TYPE.findall(seg)}), version=int(m.group(1)) if m else None)
    outcome = err = kind = None
    for k, rx in CONTRACT:
        c = rx.search(seg)
        if c:
            outcome, kind, err = "contract", k, c.group(0)[:160]
            break
    if not outcome:
        l, f = LOADED.search(seg), FAIL.search(seg)
        if l and not (f and f.start() < l.start()):
            outcome = "loaded"
        elif f:
            outcome, err = "other_failure", " | ".join(x[:140] for x in FAIL.findall(seg)[:2])
    build = h = None
    for rx in (RUNTIME, STATED):           # the program's own build line nearest before the dump; else the first after it; else the stated version
        ms = list(rx.finditer(text))
        if ms:
            b = [x for x in ms if x.start() < start]
            g = [y for y in (b[-1] if b else ms[0]).groups() if y]
            build, h = int(g[0]), g[1].lower()
            break
    if build is None:
        for rx in NOHASH:
            ms = {int(x.group(1)) for x in rx.finditer(text)}
            if ms:
                build = ms.pop() if len(ms) == 1 else -1   # ambiguous
                break
    be = next((n for n, r in BACKEND if re.search(r, text, 0 if n == "metal" else re.I)), "none named")
    return dict(needs=needs, outcome=outcome, kind=kind, error=err, build=build, hash=h, backend=be)


def resolve(p, H):
    """(release state, status) of a parsed log: by commit hash if printed, else by release number."""
    if p["hash"]:
        s = H.by_hash(p["hash"])
        return s, "ok" if s else "hash not upstream"
    if p["build"] is None:
        return None, "no build"
    if p["build"] == -1:
        return None, "ambiguous build"
    i = H.idx.get(f"b{p['build']}")
    return (H.state(i), "ok") if i is not None else (None, "not a release")
