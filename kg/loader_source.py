#!/usr/bin/env python3
"""Demands, step 1: the source of the functions with which every llama.cpp release reads hyperparameters and vocabulary and creates tensors, cut out of the git history without a checkout or a build.
Per architecture the branch of each `switch (arch)` is chosen, so a program is a tuple of pieces: functions (each a prologue with numbered holes), the branches that fill the holes, field defaults and types of the hyperparameter struct,
constants, and the maps from enumerators to key and tensor names. Equal pieces are stored once.
Usage: loader_source.py --llama-repo PATH [--out FILE]   -> data/loader_source.json.gz: {pool: [text], states: [{common: {...}, arch: {...}}], commit_state, release_state}"""
import argparse, gzip, json, os, re, sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/kg")
from contract_history import git
from tensor_history import COMMENT, close
PATHS = ["llama.cpp", "src/llama.cpp", "src/llama-arch.cpp", "src/llama-model.cpp", "src/llama-model.h", "src/llama-hparams.cpp", "src/llama-hparams.h", "src/llama-vocab.cpp", "src/llama-model-loader.cpp", "src/models"]
MAIN = [("hparams", r"(?:static\s+)?(?:void|bool)\s+llm_load_hparams\s*\("), ("hparams", r"void\s+llama_model(?:_base)?::load_hparams\s*\("), ("vocab", r"(?:static\s+)?void\s+llm_load_vocab\s*\("),
        ("vocab", r"void\s+llama_vocab::impl::load\s*\("), ("tensors", r"(?:static\s+)?(?:void|bool)\s+llm_load_tensors(?:_impl|_internal)?\s*\("), ("tensors", r"bool\s+llama_model(?:_base)?::load_tensors\s*\(")]


def split_cases(body):
    """{enumerator: text} for a switch over the architecture; labels that fall through share the text that follows."""
    out, d, last, labels = {}, 0, 0, []

    def flush(txt):
        nonlocal labels
        if labels and txt.strip():
            for a in labels:
                out[a] = out.get(a, "") + txt
            if re.search(r"\b(?:break|return|throw)\b[^;]*;\s*\}?\s*$", txt):
                labels = []
    for m in re.compile(r"[{}]|\bcase\s+LLM_ARCH_([A-Z0-9_]+)\s*:|\bdefault\s*:").finditer(body):
        g = m.group(0)
        if g in "{}":
            d += 1 if g == "{" else -1
            if g == "}" and d == 0:
                flush(body[last:m.start()]); break
            continue
        if d != 1:
            continue
        flush(body[last:m.start()]); last = m.end()
        if m.group(1):
            labels = labels + [m.group(1)]
        else:
            labels = labels + ["*"]
    return out


def cut(fn, body):
    """Function text with each switch over the architecture replaced by __HOLE(fn, n); returns (text, {(fn, n): {enumerator: text}})."""
    H, n = {}, 0
    while True:
        m = re.search(r"\bswitch\s*\(\s*(?:model\.)?arch\s*\)\s*\{", body)
        if not m:
            return body, H
        e = close(body, m.end() - 1); H[f"{fn}#{n}"] = split_cases(body[m.end() - 1:e]); body = body[:m.start()] + f'__HOLE("{fn}#{n}");' + body[e:]; n += 1


def prep(t):
    t = COMMENT.sub(lambda m: m.group(0) if m.group(0)[0] == '"' else " ", t)
    return t


def nopp(t):
    """Without preprocessor lines (both branches of a conditional stay)."""
    return re.sub(r"^[ \t]*#(?:[^\n\\]|\\\n|\\.)*", "", t, flags=re.M)


def squeeze(t):
    """Equal pieces with other spacing or log messages become one."""
    t = re.sub(r"\bLLAMA_LOG_\w+\s*\((?:[^()\"]|\"(?:\\.|[^\"\\])*\"|\((?:[^()\"]|\"(?:\\.|[^\"\\])*\"|\([^()]*\))*\))*\)\s*;", ";", t)
    return re.sub(r"\s+", " ", t).strip()


def blob(item):
    oid, raw = item; t = prep(raw.decode("utf8", "replace")); f = dict(fn={}, hole={}, meth={}, field="", const={}, kv={}, own={}, only={}, shared={}, cls={}, base={}, enum={})
    for m in re.finditer(r"^[ \t]*#define\s+(LLAMA_MAX_\w+|LLAMA_LOAD_LOCALS)\s+((?:[^\n\\]|\\\n|\\.)*)", t, re.M):
        f["const"][m.group(1)] = squeeze(m.group(2).replace("\\\n", " "))
    for m in re.finditer(r"^#define\s+(LLAMA_LOAD_LOCALS)\s*\\\n((?:[^\n]*\\\n)*[^\n]*)", t, re.M):
        f["const"][m.group(1)] = squeeze(m.group(2).replace("\\\n", " "))
    t = nopp(t)
    if re.search(r"i\s*>=\s*ne\.size\(\)", t):                                                       # the loader compares the dimensions beyond those it expects with 1
        f["const"]["CHECKS_ALL_DIMS"] = "1"
    if re.search(r"\bcreate_tensor\s*\([^(){};]*\bbool\s+optional\b", t):                                    # the last argument is `optional` and not `required`
        f["const"]["LAST_ARG_OPTIONAL"] = "1"
    for e, n in re.findall(r'\{\s*LLM_KV_([A-Z0-9_]+)\s*,\s*"([^"]+)"\s*\}', t):
        f["kv"][e] = n
    for e, n in re.findall(r'\{\s*LLM_ARCH_([A-Z0-9_]+)\s*,\s*"([^"]+)"\s*\}', t):
        f["enum"][e] = n
    g = t
    for m in re.finditer(r"\{\s*LLM_ARCH_([A-Z0-9_]+)\s*,\s*(?=\{\s*(?:\{\s*LLM_TENSOR_|\}))", t):
        x = t[m.end():close(t, m.end())]; f["own"][m.group(1)] = dict(re.findall(r'\{\s*LLM_TENSOR_([A-Z0-9_]+)\s*,\s*"([^"]+)"\s*\}', x)); g = g.replace(x, "")
    f["shared"] = dict(re.findall(r'\{\s*LLM_TENSOR_([A-Z0-9_]+)\s*,\s*"([^"]+)"\s*\}', g))
    m = re.search(r"llm_get_tensor_names\s*\(\s*llm_arch \w+\s*\)\s*\{", t)
    if m and "switch" in t[m.end():m.end() + 200]:
        i = t.index("{", t.index("switch", m.end())); f["only"] = {a: sorted(set(re.findall(r"LLM_TENSOR_([A-Z0-9_]+)", x))) for a, x in split_cases(t[i:close(t, i)]).items()}

    def add(name, m):
        i = t.index("{", m.end() - 1)
        body, h = cut(name, t[i:close(t, i)]); f["fn"][name] = squeeze(t[m.start():i]) + " " + squeeze(body)
        for k, c in h.items():
            f["hole"][k] = {a: squeeze(x) for a, x in c.items()}
    for name, p in MAIN:
        for m in re.finditer(r"^" + p + r"[^;{}]*\)\s*\{", t, re.M):
            add(name, m)
    for m in re.finditer(r"^(?:[\w:<>*&]+\s+)+(?:\*\s*)?(llama_model_\w+)::load_arch_(hparams|tensors)\s*\([^;{}]*\)\s*\{", t, re.M):
        i = t.index("{", m.end() - 1); f["cls"].setdefault(m.group(1), {})[m.group(2)] = squeeze(t[i:close(t, i)])
    for m in re.finditer(r"^[ \t]*(?:static\s+)?(?:[\w:<>*&]+\s+)+(?:\*\s*)?(?:llama_model\w*::)?(create_tensor_\w+)\s*\([^;{}]*\)\s*(?:const\s*)?\{", t, re.M):
        i = t.index("{", m.end() - 1); f["fn"][m.group(1)] = squeeze(t[m.start():close(t, i)])
    for m in re.finditer(r"^\w[^\n;{}()=]*\bllama_model(?:_base)?::(\w+)\s*\(([^;{}]*)\)\s*(?:const\s*)?\{", t, re.M):      # other member functions that read the file
        i = t.index("{", m.end() - 1); b = t[i:close(t, i)]
        if m.group(1) not in ("load_hparams", "load_tensors", "load_vocab", "create_tensor") and "llama_model_loader" in m.group(2) and len(b) < 6000:
            f["fn"].setdefault(m.group(1), squeeze(t[m.start():i] + b))
    for m in re.finditer(r"^(?:static\s[^\n;{}()=]*?|\w[^\n;{}()=]*\bllama_vocab::impl::)(\w+)\s*\(([^;{}]*(?:llama_model_loader|gguf_context)[^;{}]*)\)\s*(?:const\s*)?\{", t, re.M):   # helpers of one file, helpers of the vocabulary
        i = t.index("{", m.end() - 1); b = t[i:close(t, i)]
        if m.group(1) not in ("load", "llm_load_hparams", "llm_load_tensors", "llm_load_vocab") and len(b) < 6000:
            f["fn"].setdefault(m.group(1), squeeze(t[m.start():i] + b))
    for m in re.finditer(r"\b(\w+)\s*\(((?:llama_model_loader|llama_layer)\b[^;{}()]*=[^;{}()]*)\)\s*(?:const\s*)?;", t):          # their default arguments
        f["const"]["ARGS " + m.group(1)] = squeeze(m.group(2))
    for m in re.finditer(r"\bswitch\s*\(\s*(?:model\.)?arch\s*\)\s*\{", t):                       # factory of the class layout
        b = t[m.end() - 1:close(t, m.end() - 1)]
        if "llama_model_" in b and "create_tensor" not in b:
            for a, x in split_cases(b).items():
                c = re.search(r"\b(?:new|make_unique<)\s*(llama_model_\w+)", x)
                if c:
                    f["enum"].setdefault(a, None); f["cls"].setdefault("@", {})[a] = c.group(1)
    for a, b in re.findall(r"\b(?:struct|class)\s+(llama_model_\w+)\s*:\s*public\s+(llama_model_\w+)", t):
        f["base"][a] = b
    m = re.search(r"^struct\s+llama_hparams\s*\{", t, re.M)
    if m:
        s = t[m.end() - 1:close(t, m.end() - 1)]; f["field"] = squeeze(s)
    for m in re.finditer(r"^(?:[\w:<>*&]+\s+)+llama_hparams::(\w+)\s*\([^;{}]*\)\s*(?:const\s*)?\{", t, re.M):
        i = t.index("{", m.end() - 1); f["meth"][m.group(1)] = squeeze(t[m.start():close(t, i)])
    f["enum"] = {k: v for k, v in f["enum"].items() if v}
    return oid, f


def state(files, B, put):
    fn, hole, meth, const, kv, own, only, shared, cls, base, enum, field = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, ""
    for o in files:
        f = B[o]
        for a, b in ((fn, "fn"), (hole, "hole"), (meth, "meth"), (const, "const"), (kv, "kv"), (own, "own"), (only, "only"), (shared, "shared"), (base, "base"), (enum, "enum")):
            a.update(f[b])
        for k, v in f["cls"].items():
            cls.setdefault(k, {}).update(v)
        field = f["field"] or field
    J = lambda x: put(json.dumps(x, sort_keys=True)); inc = {}
    c = dict(fn={k: put(v) for k, v in fn.items()}, meth=J({k: v for k, v in meth.items()}), const=J(const), kv=J(kv), field=put(field)); A = {}
    for e, a in enum.items():
        h = {k: put(x[e] if e in x else x["*"]) for k, x in hole.items() if e in x or "*" in x}; k = cls.get("@", {}).get(e); top = {}
        for part in ("hparams", "tensors"):
            q = k
            while q and part not in cls.get(q, {}):
                q = base.get(q)
            if q:
                top[part] = put(cls[q][part])
                for x in {c for c in re.findall(rf"(llama_model_\w+)::load_arch_{part}", cls[q][part])}:              # the function of a parent class called by name
                    r = x
                    while r and part not in cls.get(r, {}):
                        r = base.get(r)
                    if r:
                        top[f"{x}::load_arch_{part}"] = put(cls[r][part])
        if not h and not top:
            continue
        names = own.get(e) if own else {t: n for t, n in shared.items() if e not in only or t in only[e]}
        A[a] = dict(enum=e, hole=h, cls=top, names=J(names or {}), known=e in own if own else True)
    return dict(common=c, arch=A)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--llama-repo", required=True); ap.add_argument("--history", default=f"{ROOT}/data/contract_history.json"); ap.add_argument("--out", default=f"{ROOT}/data/loader_source.json.gz"); a = ap.parse_args(); R = a.llama_repo
    D = json.load(open(a.history)); first, last = D["first"], D["last"]
    order = git(R, "log", "--reverse", "--first-parent", "--format=%H", f"{first}~1..{last}").decode().split(); pos = {c: i for i, c in enumerate(order)}
    touch = sorted(set(git(R, "log", "--first-parent", "--format=%H", f"{first}~1..{last}", "--", *PATHS).decode().split()) | {order[0]}, key=pos.get)
    off = [r[2] for r in D["releases"] if r[2] not in pos]
    ls = lambda c: [l.split()[2] for l in git(R, "ls-tree", "-r", c, "--", *PATHS).decode().splitlines() if l.endswith((".cpp", ".h"))]
    with ThreadPoolExecutor(8) as ex:
        trees = list(ex.map(ls, touch + off))
    oids = sorted({o for t in trees for o in t}); inp = ("\n".join(oids) + "\n").encode(); print(len(touch), "commits,", len(oids), "blobs", flush=True)
    git(R, "-c", "fetch.negotiationAlgorithm=noop", "fetch", "-q", "origin", "--no-tags", "--no-write-fetch-head", "--filter=blob:none", "--stdin", inp=inp)
    raw = git(R, "cat-file", "--batch", inp=inp); blobs, i = [], 0
    while i < len(raw):
        j = raw.index(b"\n", i); oid, _, n = raw[i:j].decode().split(); n = int(n); blobs.append((oid, raw[j + 1:j + 1 + n])); i = j + 2 + n
    with ProcessPoolExecutor() as ex:
        B = dict(ex.map(blob, blobs, chunksize=8))
    pool, states, at = {}, {}, []; put = lambda s: pool.setdefault(s, len(pool))
    for t in trees:
        at.append(states.setdefault(json.dumps(state(t, B, put), sort_keys=True), len(states)))
    st, k = [], 0
    for p in range(len(order)):
        while k + 1 < len(touch) and pos[touch[k + 1]] <= p:
            k += 1
        st.append(at[k])
    o = dict(zip(off, at[len(touch):])); L = [json.loads(s) for s in states]; arch = {}; S = []
    for s in L:                                                        # architecture entries are shared too
        S.append(dict(common=s["common"], arch={a: arch.setdefault(json.dumps(x, sort_keys=True), len(arch)) for a, x in s["arch"].items()}))
    out = dict(pool=list(pool), archs=[json.loads(x) for x in arch], states=S, commit_state=st, release_state=[o[r[2]] if r[2] in o else st[pos[r[2]]] for r in D["releases"]], commits=[c[:12] for c in order])
    with gzip.open(a.out, "wt", 6) as f:
        json.dump(out, f, separators=(",", ":"))
    print(len(pool), "pieces,", sum(map(len, pool)) >> 20, "MB,", len(arch), "architecture entries,", len(S), "states,", os.path.getsize(a.out) >> 10, "KB")


if __name__ == "__main__":
    main()
