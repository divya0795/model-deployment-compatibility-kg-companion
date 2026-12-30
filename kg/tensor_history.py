#!/usr/bin/env python3
"""Sixth need: which tensors every llama.cpp release creates for each architecture. A file with a tensor its architecture does not create stops the loader ("wrong number of tensors").
Three layouts: a switch over the architecture in llama.cpp, src/llama.cpp or src/llama-model.cpp whose cases call create_tensor(tn(LLM_TENSOR_X, "weight")); since late 2025 one class per
architecture in src/models/, chosen in a factory switch. Helpers and base classes are followed. Only names that end in .weight or .bias are judged. Names come from LLM_TENSOR_NAMES. No checkout, no build.
Usage: tensor_history.py --llama-repo PATH   -> data/tensor_history.json: pool of name sets, states {architecture: index into the pool}, and the state of each commit of data/contract_history.json"""
import argparse, json, os, re, sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/kg")
from contract_history import git
PATHS = ["llama.cpp", "src/llama.cpp", "src/llama-arch.cpp", "src/llama-model.cpp", "src/models"]
TN = re.compile(r'\btn\s*\(\s*LLM_TENSOR_([A-Z0-9_]+)\s*(?:,\s*"([a-z_0-9.]+)")?')
COMMENT = re.compile(r'"(?:\\.|[^"\\\n])*"|//[^\n]*|/\*.*?\*/', re.S)


def close(t, i):
    """Offset after the brace that closes the one at i. Strings with braces do not occur in the parts read."""
    d = 0
    for m in re.compile(r"[{}]").finditer(t, i):
        d += 1 if m.group(0) == "{" else -1
        if d == 0:
            return m.end()
    return len(t)


def cases(body):
    """Split a switch body into (labels, text) at its own case labels; labels that share text stay together, fall-through is followed."""
    out, d, last, labels, i = [], 0, 0, [], 0
    for m in re.compile(r"[{}]|\bcase\s+LLM_ARCH_([A-Z0-9_]+)\s*:|\bdefault\s*:").finditer(body):
        g = m.group(0)
        if g in "{}":
            d += 1 if g == "{" else -1; continue
        if d != 1:
            continue
        txt = body[last:m.start()]
        if labels and txt.strip():
            out.append([labels, txt]); labels = [] if re.search(r"\b(break|return|throw)\b", txt) else list(labels)
        labels = labels + [m.group(1)] if m.group(1) else labels
        last = m.end()
        if g.startswith("default"):
            labels = []
    if labels:
        out.append([labels, body[last:]])
    return out


def blob(item):
    oid, raw = item; t = COMMENT.sub(lambda m: m.group(0) if m.group(0)[0] == '"' else " ", raw.decode("utf8", "replace"))
    f = dict(names={}, own={}, only={}, arch={}, func={}, cls={}, base={}); g = t
    for m in re.finditer(r"\{\s*LLM_ARCH_([A-Z0-9_]+)\s*,\s*(?=\{\s*(?:\{\s*LLM_TENSOR_|\}))", t):                 # until December 2025 every architecture has its own map of names
        x = t[m.end():close(t, m.end())]; f["own"][m.group(1)] = dict(re.findall(r'\{\s*LLM_TENSOR_([A-Z0-9_]+)\s*,\s*"([^"]+)"\s*\}', x)); g = g.replace(x, "")
    for e, n in re.findall(r'\{\s*LLM_TENSOR_([A-Z0-9_]+)\s*,\s*"([^"]+)"\s*\}', g):
        f["names"].setdefault(e, set()).add(n)
    m = re.search(r"llm_get_tensor_names\s*\(\s*llm_arch \w+\s*\)\s*\{", t)                                             # then, for some releases, a list of the tensors tn() accepts
    if m and "switch" in t[m.end():m.end() + 200]:
        i = t.index("{", t.index("switch", m.end())); f["only"] = {a: sorted(set(re.findall(r"LLM_TENSOR_([A-Z0-9_]+)", x))) for labels, x in cases(t[i:close(t, i)]) for a in labels}
    calls = lambda s: sorted(set(re.findall(r"\b(create_tensor_\w+|create_\w+|load_\w+|llama_model_\w+::load_arch_tensors)\s*\(", s)) - {"create_tensor"})
    # an enumerator outside tn(..., "suffix") is an argument of a helper or an entry of a table: both suffixes count as created
    use = lambda s: (sorted({(a, b) for a, b in TN.findall(s) if b} | {(a, x) for a in re.findall(r"\bLLM_TENSOR_([A-Z0-9_]+)", TN.sub(lambda m: "" if m.group(2) else m.group(0), s)) for x in ("weight", "bias")}), calls(s))
    for m in re.finditer(r"switch\s*\(\s*(?:model\.)?arch\s*\)\s*\{", t):                # layout A, and the factory of layout B
        b = t[m.end() - 1:close(t, m.end() - 1)]; tensors = "LLM_TENSOR_" in b and "create_tensor" in b
        if not tensors and "llama_model_" not in b:
            continue
        for labels, x in cases(b):
            c = re.search(r"\b(?:new|make_unique<)\s*(llama_model_\w+)", x)
            for a in labels:
                if tensors:
                    u = use(x); o = f["arch"].setdefault(a, [[], []]); o[0] += u[0]; o[1] += u[1]
                elif c:
                    f["cls"][a] = c.group(1)
    for m in re.finditer(r"\b(llama_model_\w+)::load_arch_tensors\s*\([^)]*\)\s*\{", t):
        f["func"][m.group(1) + "::load_arch_tensors"] = use(t[m.end() - 1:close(t, m.end() - 1)])
    for m in re.finditer(r"^[\w:<>*& ]*?\b(?:llama_model\w*::)?(create_tensor_\w+|create_\w+|load_\w+)\s*\([^;{}]*\)\s*(?:const\s*)?\{", t, re.M):       # helpers
        f["func"].setdefault(m.group(1), use(t[m.end() - 1:close(t, m.end() - 1)]))
    for m in re.finditer(r"\bauto\s+(create_\w+|load_\w+)\s*=\s*\[[^\]]*\]\s*\([^{}]*?\)[^{;]*\{", t):                                                    # lambdas
        if m.group(1) != "create_tensor":
            f["func"].setdefault(m.group(1), use(t[m.end() - 1:close(t, m.end() - 1)]))
    for a, b in re.findall(r"\b(?:struct|class)\s+(llama_model_\w+)\s*:\s*public\s+(llama_model_\w+)", t):
        f["base"][a] = b
    f["names"] = {k: sorted(v) for k, v in f["names"].items()}
    return oid, f


def state(files, B):
    fs = [B[o] for o in files]; nm, func, cls, base, arch, own, only = {}, {}, {}, {}, {}, {}, {}
    for f in fs:
        own.update(f["own"]); only.update(f["only"])
        for k, v in f["names"].items():
            nm.setdefault(k, set()).update(v)
        func.update({k: v for k, v in f["func"].items() if v[0] or v[1] or k not in func}); cls.update(f["cls"]); base.update(f["base"])
        for a, (u, c) in f["arch"].items():
            o = arch.setdefault(a, [[], []]); o[0] += u; o[1] += c

    def follow(u, c):
        s, todo, seen = set(map(tuple, u)), list(c), set()
        while todo:
            k = todo.pop()
            if k not in seen and k in func:
                seen.add(k); s |= set(map(tuple, func[k][0])); todo += func[k][1]
        return s
    for a, c in cls.items():
        while c and c + "::load_arch_tensors" not in func:                                  # inherited
            c = base.get(c)
        if c:
            u = func[c + "::load_arch_tensors"]; o = arch.setdefault(a, [[], []]); o[0] += u[0]; o[1] += u[1]
    out = {}
    for a, (u, c) in arch.items():
        name = (lambda e: [own[a][e]] if e in own.get(a, ()) else []) if own else (lambda e: nm.get(e, ()) if a not in only or e in only[a] else [])
        n = {f"{x}.{s}" for e, s in follow(u, c) for x in name(e)}
        if n:
            out[a] = tuple(sorted(n))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--llama-repo", required=True); ap.add_argument("--history", default=f"{ROOT}/data/contract_history.json"); ap.add_argument("--out", default=f"{ROOT}/data/tensor_history.json"); a = ap.parse_args(); R = a.llama_repo
    D = json.load(open(a.history)); first, last = D["first"], D["last"]
    order = git(R, "log", "--reverse", "--first-parent", "--format=%H", f"{first}~1..{last}").decode().split(); pos = {c: i for i, c in enumerate(order)}
    assert [c[:12] for c in order] == D["commit12"]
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
        B = dict(ex.map(blob, blobs, chunksize=16))
    enum = {}
    for _, raw in blobs:
        for e, n in re.findall(r'\{\s*LLM_ARCH_([A-Z0-9_]+)\s*,\s*"([^"]+)"\s*\}', raw.decode("utf8", "replace")):
            enum.setdefault(e, n)
    pool, states, at = {}, {}, []
    for t in trees:
        s = {enum[k]: pool.setdefault(v, len(pool)) for k, v in state(t, B).items() if k in enum}; at.append(states.setdefault(json.dumps(s, sort_keys=True), len(states)))
    st, k = [], 0
    for p in range(len(order)):
        while k + 1 < len(touch) and pos[touch[k + 1]] <= p:
            k += 1
        st.append(at[k])
    o = dict(zip(off, at[len(touch):]))
    json.dump(dict(pool=[list(p) for p in pool], states=[json.loads(s) for s in states], commit_state=st, release_state=[o[r[2]] if r[2] in o else st[pos[r[2]]] for r in D["releases"]]), open(a.out, "w"), separators=(",", ":"))
    print(len(pool), "name sets,", len(states), "states; last release:", len(json.loads(list(states)[at[len(touch) - 1]])), "architectures")


if __name__ == "__main__":
    main()
