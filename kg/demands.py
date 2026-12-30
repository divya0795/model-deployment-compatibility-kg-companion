#!/usr/bin/env python3
"""Demands, step 3: which loading programs (data/loader_source.json.gz) refuse which file, by interpreting each program on the file's header (kg/loader_interp.py).
Usage: demands.py --headers FILE [FILE ...] [--jobs N] [--source FILE] [--out FILE]   -> data/demands.json.gz: {files: [[id, file, index into the pool]], pool: [{state of the loader source: [kind, detail]}]}
FILE is written by kg/full_headers.py. A state that is not listed accepts the file as far as the interpreter can tell, or refuses it already for one of the six kinds of need."""
import argparse, collections, gzip, json, os, re, sys, time
from concurrent.futures import ProcessPoolExecutor
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/kg")
import loader_interp as L
from contract import History, TYPE_ID, violations
PR = HI = None; SIG = {}


def init(src):
    global PR, HI
    PR = L.Programs(src); HI = History(programs=True)


def needs(r):
    """The six kinds of need, from a line of full_headers.py."""
    kv = {k: v[1] for k, v in r["kv"].items() if v[0] != 9}; g = lambda k: kv.get(k) if isinstance(kv.get(k), str) else None; T = r["tensors"]
    return dict(arch=g("general.architecture"), tok=g("tokenizer.ggml.model"), pre=g("tokenizer.ggml.pre"), types=sorted({TYPE_ID.get(t, f"number {t}") for _, _, t in T}), version=r["version"],
                tensors=frozenset(n for n in (re.sub(r"(?<=\.)\d+(?=\.)", "%d", x[0]) for x in T) if n.endswith((".weight", ".bias"))))


def judge(r, pr, states):
    """({state: (kind, detail)}, number of programs, number of crashes of the interpreter)."""
    h = L.Header(r); by = collections.defaultdict(list); out = {}; bad = 0
    for i in states:
        k = pr.key(i, h.arch)
        if k[1] is not None:
            if k not in SIG:
                SIG[k] = L.signature(pr.program(i, h.arch))
            by[SIG[k]].append(i)
    for S in by.values():
        try:
            o = L.refusal(pr.program(S[0], h.arch), h)
        except (RecursionError, ArithmeticError, LookupError, TypeError, ValueError, AttributeError):
            o = None; bad += 1
        if o:
            out.update({s: o for s in S})
    return out, len(by), bad


def both(r, f, hist, pr):
    """Judge the programs of the states that accept the file by the six kinds of need; the others need no judgement. Applications may ship a release with its check of the pre-tokenizer switched off,
    so programs that refuse only the pre-tokenizer are judged too, with the default one (violations() never reports a demand beside a need, so upstream releases are not affected)."""
    V = [violations(s, f) for s in hist.states]; o, n, bad = judge(r, pr, sorted({s["program"] for s, v in zip(hist.states, V) if not v}))
    done = {s["program"] for s, v in zip(hist.states, V) if not v}; rest = sorted({s["program"] for s, v in zip(hist.states, V) if v == ["pre"]} - done)
    if rest:
        q, m, c = judge(dict(r, kv=dict(r["kv"], **{"tokenizer.ggml.pre": [8, "default"]})), pr, rest); o = {**o, **q}; n += m; bad += c
    return o, n, bad


def one(line):
    r = json.loads(line); o, n, bad = both(r, needs(r), HI, PR); return r["id"], r["file"], {str(k): [v[0], v[1][:120]] for k, v in o.items()}, n, bad


def arch(line):
    i = line.find('"general.architecture": [8, "'); return line[i + 29:i + 70] if i > 0 else ""


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--headers", nargs="+", required=True); ap.add_argument("--jobs", type=int, default=9); ap.add_argument("--source", default=f"{ROOT}/data/loader_source.json.gz"); ap.add_argument("--out", default=f"{ROOT}/data/demands.json.gz"); a = ap.parse_args(); t = time.time()
    lines = sorted((l for f in a.headers for l in open(f) if '"tensors"' in l and '"kv"' in l), key=arch); pool, F, n, bad = {}, [], 0, 0
    with ProcessPoolExecutor(a.jobs, initializer=init, initargs=(a.source,)) as ex:
        for i, (id_, f, o, k, b) in enumerate(ex.map(one, lines, chunksize=12)):
            F.append([id_, f, pool.setdefault(json.dumps(o, sort_keys=True), len(pool))]); n += k; bad += b
            if i % 500 == 499:
                print(i + 1, "of", len(lines), n, "interpretations", bad, "crashes", int(time.time() - t), "s", flush=True)
    with gzip.open(a.out, "wt", 6) as g:
        json.dump(dict(files=sorted(F), pool=[json.loads(x) for x in pool]), g, separators=(",", ":"))
    print("done", len(F), "files,", n, "interpretations,", bad, "crashes,", len(pool), "distinct results,", int(time.time() - t), "s,", os.path.getsize(a.out) >> 10, "KB")


if __name__ == "__main__":
    main()
