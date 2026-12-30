#!/usr/bin/env python3
"""Studies W and X: floors and boundaries under the contract with both sides, tested by loading. The file has its true header and tensor table and a hole for its weights; a load passes when the loader has created all tensors.
W (--part floors): open census files drawn by hash, 300 random and 100 popular, none loaded in F, R or V. Each is loaded with a published program on the floor (the first published release from the floor on; every release between accepts it) and
before it (the last published release before the floor that refuses it, with every release between also refusing it).
X (--part boundaries): one file for every distinct boundary of the accepted intervals of all census files, loaded in the same way on both sides.
D (--part newest): every census file, other than parts of split files, that meets all six needs of the newest release and not its demands, loaded with that release; prediction: refused.
The rule is the same on both sides and has no exception: the accepting release passes, the refusing one ends with an error.
Usage: two_sided.py --work DIR --part floors|boundaries|newest [--jobs N]   [--replace-dead]   (resumable) -> results/two_sided_{part}.jsonl;   --plan writes the predictions to data/two_sided_{part}_plan.jsonl and loads nothing"""
import argparse, collections, hashlib, json, os, re, shutil, sys, threading
from concurrent.futures import ThreadPoolExecutor
import boundary_build as BB, boundary_llama as B, boundary_six as S
from contract import History, demands, file_needs, tensor_names, violations
ROOT = B.ROOT; H = History(programs=True); N = len(H.rel); LOCK = threading.Lock(); TAG = {}
SPLIT = re.compile(r"-of-\d{5}")
DEAD = {x["release"] for n in ("boundary_six", "boundary_regress", "census_check") for r in map(json.loads, open(f"{ROOT}/results/{n}.jsonl")) for x in r.get("runs", []) if x["outcome"] == "program does not start"}; PUB = {t for t in B.PROG if t not in DEAD}          # published programs whose archive is complete


def files():
    """[(row, needs, accepted intervals)] of the census files that have a complete tensor table."""
    nm, dm = tensor_names(), demands(); sha = {r["id"]: r["sha"] for r in map(json.loads, open(f"{ROOT}/data/census_sample.jsonl"))}
    for r in map(json.loads, open(f"{ROOT}/data/census_headers.jsonl")):
        a = (r.get("kv") or {}).get("general.architecture")
        if r.get("error") or not a or a in ("clip", "imatrix") or r["kv"].get("general.type") in ("adapter", "mmproj", "imatrix", "vocab") or (r["id"], r["file"]) not in dm:
            continue
        f = file_needs(r, B.TY.get(r["id"]), B.KNOWN, nm, dm)[0]
        yield dict(id=r["id"], file=r["file"], sha=sha.get(r["id"]) or "main", random=r["random"], top=r["top"], split=bool(SPLIT.search(r["file"]))), f, H.intervals(f)


def bracket(i, ok, f):
    """(refusing, accepting) published releases around boundary i, where the release i differs from i - 1. ok: whether i accepts. Both lie in the runs of equal verdicts that meet at i."""
    a = next((k for k in walk(i - 1, -1, not ok, f) if H.names[k] in PUB), None); b = next((k for k in walk(i, 1, ok, f) if H.names[k] in PUB), None)
    return (a, b) if ok else (b, a)


def walk(i, step, ok, f):
    memo = {}
    while 0 <= i < N:
        s = H.rel[i][3]
        if s not in memo:
            memo[s] = not violations(H.states[s], f)
        if memo[s] != ok:
            return
        yield i; i += step


def used():
    """Repositories that were loaded in an earlier study."""
    u = set()
    for n in ("boundary_llama", "boundary_six", "boundary_regress", "census_check"):
        for r in map(json.loads, open(f"{ROOT}/results/{n}.jsonl")):
            if r.get("file"):
                u.add(r["repository"] if "repository" in r else r["file"]["id"])
    return u


def plan(part):
    key = lambda p, i: hashlib.sha256(f"{p}:{i}".encode()).hexdigest(); J = []
    F = list(files())
    if part == "floors":
        old = used()
        for g, n in (("random", 300), ("top", 100)):
            X = sorted((x for x in F if x[0][g] and x[2] and x[2][-1][1] == N - 1 and x[0]["id"] not in old), key=lambda x: key("W", x[0]["id"]))[:n]
            J += [(dict(group=g, boundary=H.names[iv[-1][0]], side="start"), r, f, bracket(iv[-1][0], True, f)) for r, f, iv in X]
    elif part == "newest":
        s = H.state(N - 1); k = next(i for i in range(N - 1, -1, -1) if H.names[i] in PUB and H.rel[i][3] == H.rel[N - 1][3])
        J = [(dict(group="newest", boundary=H.names[N - 1], side="end"), r, f, (k, None)) for r, f, _ in F if not r["split"] and violations(s, f) and not violations(s, {a: b for a, b in f.items() if a != "refused_by"})]
    else:
        T = collections.defaultdict(list)
        for x in F:
            for p, q in x[2]:
                if p > 0:
                    T["start", p].append(x)
                if q < N - 1:
                    T["end", q + 1].append(x)
        for (side, i), X in sorted(T.items(), key=lambda t: t[0][1]):
            r, f, _ = min(X, key=lambda x: (x[0]["split"], key("X", x[0]["id"]))); J.append((dict(group="boundary", boundary=H.names[i], side=side, files=len(X), files_random=sum(x[0]["random"] for x in X)), r, f, bracket(i, side == "start", f)))
    out = []
    for h, r, f, (no, yes) in J:
        b = H.idx[h["boundary"]]; i = b - (h["side"] == "start")          # i: the refusing release at the boundary
        built = part != "newest" and b > 0 and (no is None or yes is None)
        if built:                                                                         # no published program on both sides: the two releases at the boundary are built from source
            no, yes = i, b if h["side"] == "start" else b - 1
        why = violations(H.state(i), f) if i >= 0 else []; w = f.get("refused_by", {}).get(H.state(i)["program"]) if i >= 0 else None
        out.append(dict(h, program="built" if built else "published", repository=r["id"], file=r["file"], sha=r["sha"], split=r["split"], cause=why, detail=w[1] if w and w[0] in why else None, refuses=None if no is None else H.names[no], accepts=None if yes is None else H.names[yes],
                        predicted=violations(H.state(no), f) if no is not None else None, apart=None if no is None or yes is None else abs(yes - no)))
    return out


def shared(tag, work, built, cmake):
    """One copy of each program for all files."""
    with LOCK:
        l = TAG.setdefault((tag, built), threading.Lock())
    with l:
        if not built:
            return S.exe_of(B.program(tag, work))
        d = f"{work}/built"
        if not os.path.exists(f"{d}/{tag}/done"):
            os.makedirs(d, exist_ok=True); BB.build(tag, d, 3, cmake, True); open(f"{d}/{tag}/done", "w").close()
        return S.exe_of(f"{d}/{tag}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work"); ap.add_argument("--part", required=True, choices=("floors", "boundaries", "newest")); ap.add_argument("--jobs", type=int, default=9); ap.add_argument("--cmake", default="cmake"); ap.add_argument("--plan", action="store_true"); ap.add_argument("--replace-dead", action="store_true", help="boundaries whose published program turned out not to start: build both releases from source and load again"); a = ap.parse_args(); p, out = f"{ROOT}/data/two_sided_{a.part}_plan.jsonl", f"{ROOT}/results/two_sided_{a.part}.jsonl"
    if a.plan:
        P = plan(a.part)
        with open(p, "w") as g:
            g.writelines(json.dumps(x) + "\n" for x in P)
        print(len(P), dict(collections.Counter(f"{x['group']} {x['program']}" for x in P)), "no pair:", [x["repository"] for x in P if x["accepts"] is None and a.part != "newest"], "programs:", len({x[k] for x in P for k in ("refuses", "accepts")} - {None}), "| causes:", collections.Counter("+".join(x["cause"]) for x in P).most_common()); return
    dead = {}
    if a.replace_dead:
        R = [json.loads(l) for l in open(out)]; bad = lambda r: any(x["outcome"] == "program does not start" for x in r.get("runs", {}).values())
        for r in filter(bad, R):
            b = H.idx[r["boundary"]]; f = next(f for x, f, _ in files() if x["id"] == r["repository"]); no, yes = (b - 1, b) if r["side"] == "start" else (b, b - 1)
            dead[r["group"], r["boundary"], r["side"], r["repository"]] = dict(program="built", refuses=H.names[no], accepts=H.names[yes], predicted=violations(H.state(no), f), apart=1, published_program_does_not_start=[r["refuses"], r["accepts"]])
        with open(out, "w") as g:
            g.writelines(json.dumps(r) + "\n" for r in R if not bad(r))
    done = {(r["group"], r["boundary"], r["side"], r["repository"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set(); os.makedirs(a.work, exist_ok=True)

    def one(x):
        w = f"{a.work}/f-{hashlib.sha256((x['group'] + x['side'] + x['boundary'] + x['repository']).encode()).hexdigest()[:12]}"; os.makedirs(w, exist_ok=True); r = dict(x, runs={})
        try:
            path = B.prepare(dict(id=x["repository"], file=x["file"], sha=x["sha"]), None, w)
            for k in ("refuses", "accepts"):
                if x[k]:
                    exe = shared(x[k], a.work, x["program"] == "built", a.cmake); r["runs"][k] = S.load(exe, path) if exe else dict(outcome="program does not start", error="no program in the archive")
        except Exception as e:
            r["skipped"] = f"{type(e).__name__}: {e}"[:200]
        shutil.rmtree(w, ignore_errors=True)
        with LOCK, open(out, "a") as g:
            g.write(json.dumps(r).replace(os.path.expanduser("~"), "/Users/USER") + "\n")
        print(x["group"], x["boundary"], x["side"], x["repository"], r.get("skipped") or {k: v["outcome"] + ("" if (v["outcome"] == "passed") == (k == "accepts") else " <<< " + str(v["error"])[-160:]) for k, v in r["runs"].items()}, flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(one, [dict(x, **dead.get((x["group"], x["boundary"], x["side"], x["repository"]), {})) for x in map(json.loads, open(p)) if (x["group"], x["boundary"], x["side"], x["repository"]) not in done]))


if __name__ == "__main__":
    main()
