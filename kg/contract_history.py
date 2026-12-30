#!/usr/bin/env python3
"""What every llama.cpp release accepts, from the first GGUF release to the last tag (design/contract_study_design.md, A).

Walks the first-parent history between two tags, takes each commit that touches a contract file, and extracts from
those files the load conditions of the frozen extractor (kg/collect_engines.py, same patterns) plus the tokenizer models
and for which of them the loader reads the file's
pre-tokenizer name (tok_bpe: BPE vocabularies whose branch does not set the name itself). Facts are computed
once per distinct blob. No checkout, no build.

Output (JSON): releases = [[tag, date, commit, state index]], states = [{arch, tok, tok_bpe, pre, type, ...}].
Usage: contract_history.py --llama-repo PATH --first b1046 --last b13719 --out data/contract_history.json
"""
import argparse, json, os, re, subprocess, sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collect_engines
from collect_engines import builder_switches
# 2023 layout: `result = llm_build_llama(lctx, ...)`, before the frozen extractor's first release
collect_engines.BUILDER = re.compile(collect_engines.BUILDER.pattern + r"|result\s*=\s*llm_build_[a-z0-9_]+\(")

PATHS = ["llama.cpp", "src/llama.cpp", "src/llama-arch.cpp", "src/llama-model.cpp", "src/llama-vocab.cpp",
         "ggml.h", "ggml/include/ggml.h", "ggml/include/gguf.h", "ggml/src/gguf.cpp", "ggml.c", "ggml/src/ggml.c"]


def git(repo, *a, inp=None):
    return subprocess.run(["git", "-C", repo, *a], capture_output=True, check=True, input=inp).stdout


def blob_facts(item):
    oid, raw = item
    t = raw.decode("utf8", "replace")
    f = {}
    f["names"] = [(e, n) for e, n in re.findall(r'\{\s*LLM_ARCH_([A-Z0-9_]+)\s*,\s*"([^"]+)"\s*\}', t) if n != "(unknown)"]
    f["built"] = sorted({x for b in builder_switches(t) for x in re.findall(r"case\s+LLM_ARCH_([A-Z0-9_]+)\s*:", b)})
    f["pre"] = sorted(set(re.findall(r'tokenizer_pre\s*==\s*"([^"]+)"', t)))
    f["pre_checked"] = "unknown pre-tokenizer type" in t
    # tokenizer models: every name compared in an if-condition; BPE if the branch body assigns the BPE type
    toks, bpe = set(), set()
    conds = list(re.finditer(r'if\s*\(([^{;]*?tokenizer_(?:model|name)\s*==\s*"[^{;]*?)\)\s*\{', t))
    for i, m in enumerate(conds):
        ns = re.findall(r'tokenizer_(?:model|name)\s*==\s*"([^"]+)"', m.group(1))
        end = conds[i + 1].start() if i + 1 < len(conds) else m.end() + 3000
        toks |= set(ns)
        if re.search(r"type\s*=\s*LLAMA_VOCAB_TYPE_BPE", t[m.end():end]):
            bpe |= set(ns) if not re.search(r'tokenizer_pre\s*=\s*"', t[m.end():end]) else set()  # name fixed by the loader
    f["tok"], f["tok_bpe"] = sorted(toks), sorted(bpe)
    f["tok_checked"] = bool(re.search(r"throw[^;]*unknown tokenizer", t))
    f["type"] = [(a, int(b)) for a, b in re.findall(r"^\s*GGML_TYPE_([A-Z0-9_]+)\s*=\s*(\d+)", t, re.M) if a != "COUNT"]
    v = re.search(r"#define\s+GGUF_VERSION\s+(\d+)", t)
    f["gguf_version"] = int(v.group(1)) if v else None
    f["v1_rejected"] = bool(re.search(r"GGUFv1 is no longer supported", t))
    f["newer_rejected"] = bool(re.search(r"only supports up to version", t))
    return oid, f


def state(files, B):
    fs = [B[o] for o in files.values()]
    e2n = {e: n for f in fs for e, n in f["names"]}
    u = lambda k: sorted({x for f in fs for x in f[k]})
    ty = dict(x for f in fs for x in f["type"])
    return dict(arch_named=sorted(set(e2n.values())), arch=sorted({e2n[e] for e in u("built") if e in e2n}),
                tok=u("tok"), tok_bpe=u("tok_bpe"), tok_checked=any(f["tok_checked"] for f in fs),
                pre=u("pre"), pre_checked=any(f["pre_checked"] for f in fs), type=ty,
                gguf_version=max([f["gguf_version"] for f in fs if f["gguf_version"]] or [0]) or None,
                v1_rejected=any(f["v1_rejected"] for f in fs), newer_rejected=any(f["newer_rejected"] for f in fs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-repo", required=True); ap.add_argument("--first", default="b1046")
    ap.add_argument("--last", default="b13719"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); R = a.llama_repo
    order = git(R, "log", "--reverse", "--first-parent", "--format=%H %cI", f"{a.first}~1..{a.last}").decode().split("\n")
    order = [l.split() for l in order if l]
    pos = {c: i for i, (c, _) in enumerate(order)}
    touch = git(R, "log", "--reverse", "--first-parent", "--format=%H", f"{a.first}~1..{a.last}", "--", *PATHS).decode().split()
    touch = sorted(set(touch) | {order[0][0]}, key=pos.get)
    tags = [l.split() for l in git(R, "for-each-ref", "--format=%(refname:strip=2) %(objectname) %(*objectname)", "refs/tags").decode().splitlines()]
    tags = [(t[0], t[-1]) for t in tags if re.fullmatch(r"b\d+", t[0])]
    lo, hi = int(a.first[1:]), int(a.last[1:])
    off = [(n, c) for n, c in tags if c not in pos and lo <= int(n[1:]) <= hi]   # tagged off the first-parent line: own tree
    ls = lambda c: {l.split("\t")[1]: l.split()[2] for l in git(R, "ls-tree", c, "--", *PATHS).decode().splitlines()}
    with ThreadPoolExecutor(8) as ex:
        trees = list(ex.map(ls, touch))
        otrees = list(ex.map(ls, [c for _, c in off]))
    oids = sorted({o for t in trees + otrees for o in t.values()})
    inp = ("\n".join(oids) + "\n").encode()
    git(R, "-c", "fetch.negotiationAlgorithm=noop", "fetch", "-q", "origin", "--no-tags", "--no-write-fetch-head",
        "--filter=blob:none", "--stdin", inp=inp)
    raw = git(R, "cat-file", "--batch", inp=inp); blobs, i = [], 0
    while i < len(raw):
        j = raw.index(b"\n", i); oid, _, n = raw[i:j].decode().split(); n = int(n)
        blobs.append((oid, raw[j + 1:j + 1 + n])); i = j + 2 + n
    with ProcessPoolExecutor() as ex:
        B = dict(ex.map(blob_facts, blobs, chunksize=16))
    states, at = [], []            # at = (position, state index)
    for c, t in zip(touch, trees):
        s = state(t, B)
        if not states or s != states[-1]:
            states.append(s)
        at.append((pos[c], len(states) - 1))
    rel = [(pos[c], int(n[1:]), n, c) for n, c in tags if c in pos]
    rel.sort(); out, k = [], 0
    for p, _, name, c in rel:
        while k + 1 < len(at) and at[k + 1][0] <= p:
            k += 1
        out.append([name, order[p][1], c, at[k][1]])
    for (n, c), t in zip(off, otrees):
        states.append(state(t, B))
        out.append([n, git(R, "log", "-1", "--format=%cI", c).decode().strip(), c, len(states) - 1])
    out.sort(key=lambda r: int(r[0][1:]))
    st, k = [], 0                  # state of every first-parent commit, so that a build is resolvable by hash
    for p in range(len(order)):
        while k + 1 < len(at) and at[k + 1][0] <= p:
            k += 1
        st.append(at[k][1])
    json.dump(dict(first=a.first, commit12=[c[:12] for c, _ in order], commit_state=st, last=a.last, head=order[-1][0], commits=len(order), commits_touching=len(touch), blobs=len(oids),
                   releases=out, states=states), open(a.out, "w"), separators=(",", ":"))
    print(len(order), "commits,", len(touch), "touch contract files,", len(oids), "blobs,", len(out), "releases,", len(off), "off the main line,", len(states), "states")


if __name__ == "__main__":
    main()
