#!/usr/bin/env python3
"""Study F with six kinds of need. Every distinct boundary of the compatible sets of the census files: the floors ("start") and the releases that withdraw support ("end"). One file per boundary, chosen by hash,
is loaded with the release on each side. Published macOS arm64 programs where both exist (the nearest one with the same contract state counts), otherwise both are built from source. The file has its true header and tensor
table and a hole for its weights; the load is stopped when the loader has created all tensors, which is after all six checks. Also: files that five kinds accept on the newest release and six reject ("newest").
Usage: boundary_six.py --work DIR --part published|built|newest [--jobs N] [--cmake PATH]   (resumable) -> results/boundary_six.jsonl"""
import argparse, collections, glob, hashlib, json, os, re, shutil, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import boundary_llama as B, boundary_build as BB
from contract import file_needs, tensor_names, violations
H, ROOT = B.H, B.ROOT; N = len(H.rel); LOCK = threading.Lock(); PASSED = re.compile(r"mem required|model buffer size|offloading \d+|offloaded \d+/")
ERR = B.ERR + [("type", r"TYPE_\w+ REMOVED"), ("tensors", r"wrong number of tensors|missing tensor '|tensor '[^'\n]*' (?:not found|is missing)")]


def load(exe, path):
    env = dict(os.environ, DYLD_LIBRARY_PATH=os.path.dirname(exe), LLAMA_ARG_OFFLINE="1"); env.pop("HF_TOKEN", None); extra = ["-v"]
    for _ in range(2):
        p = subprocess.Popen([exe, "-m", path, "-p", "a", "-n", "0", "-c", "32", "-ngl", "0", *extra], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=os.path.dirname(exe), env=env)
        k = threading.Timer(240, p.kill); k.start(); t = ""; ok = False
        for l in p.stdout:
            t = (t + l.decode("utf8", "replace"))[-400000:]
            if PASSED.search(l.decode("utf8", "replace")):
                ok = True; p.kill(); break
        code = p.wait(); late = not k.is_alive(); k.cancel()
        if ok:
            return dict(outcome="passed", error=None, exit=None)
        if re.search(r"(?:unknown|invalid) (?:argument|option|parameter)[^\n]*-v", t):
            extra = []; continue
        break
    if late:
        return dict(outcome="timeout", error=t[-200:], exit=code)
    if "Library not loaded" in t:
        return dict(outcome="program does not start", error=re.search(r"Library not loaded[^\n]*", t).group(0)[:120], exit=code)
    for kind, rx in ERR:
        m = re.search(r"[^\n]*(?:" + rx + r")[^\n]*", t, re.I)
        if m and code != 0:
            return dict(outcome="contract", kind=kind, error=m.group(0)[-220:], exit=code)
    e = [l for l in t.split("\n") if re.search(r"error|failed|assert|dyld", l, re.I)]
    return dict(outcome="passed" if code == 0 else "other failure", error=("; ".join(e) or t[-150:])[:300] if code else None, exit=code)


def exact(runs):
    """The release predicted to refuse stops at one of the six checks and the other one does not. Where a tensor is the predicted cause, any load error of the first counts if the second creates all tensors."""
    no = [x for x in runs if x["predicted"]]; yes = [x for x in runs if not x["predicted"]]
    ok = lambda x: x["outcome"] == "contract" or (x["outcome"] == "other failure" and "tensors" in x["predicted"] and all(y["outcome"] == "passed" for y in yes))
    return all(ok(x) for x in no) and all(y["outcome"] in ("passed", "other failure") for y in yes)


def exe_of(d):
    return next((p for n in ("llama-completion", "llama-cli", "main") for p in glob.glob(f"{d}/**/{n}", recursive=True) if os.path.isfile(p)), None)


def tasks():
    """{(side, boundary): [(split, hash, file, needs)]}: side start = first accepted release i, side end = first rejecting release i."""
    T = collections.defaultdict(list); new = []; nm = tensor_names(); sha = {r["id"]: r["sha"] for r in map(json.loads, open(f"{ROOT}/data/census_sample.jsonl"))}
    for r in map(json.loads, open(f"{ROOT}/data/census_headers.jsonl")):
        a = (r.get("kv") or {}).get("general.architecture")
        if r.get("error") or not a or a in ("clip", "imatrix"):
            continue
        f = file_needs(r, B.TY.get(r["id"]), B.KNOWN, nm)[0]; x = (bool(re.search(r"-of-\d{5}", r["file"])), hashlib.sha256(r["id"].encode()).hexdigest(), dict(id=r["id"], file=r["file"], sha=sha.get(r["id"]) or "main"), f)
        iv = H.intervals(f)
        for k, (p, q) in enumerate(iv):
            if p > 0:
                T["start", p].append(x)
            if q < N - 1:
                T["end", q + 1].append(x)
        if not violations({k: v for k, v in H.state(N - 1).items() if k != "tensors"}, f) and violations(H.state(N - 1), f):
            new.append(x)
    return T, new


def near(i, step):
    """Nearest published release from i in direction step whose contract state equals that of i, or None."""
    while 0 <= i < N:
        if H.names[i] in B.PROG:
            return i
        if not (0 <= i + step < N) or H.rel[i + step][3] != H.rel[i][3]:
            return None
        i += step


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--part", required=True); ap.add_argument("--jobs", type=int, default=8); ap.add_argument("--make-jobs", type=int, default=3); ap.add_argument("--cmake", default="cmake"); ap.add_argument("--list", action="store_true"); a = ap.parse_args(); os.makedirs(a.work, exist_ok=True)
    out = f"{ROOT}/results/boundary_six.jsonl"; old = [json.loads(l) for l in open(out)] if os.path.exists(out) else []; done = {(r["side"], r["boundary"]) for r in old if r.get("runs")}; T, new = tasks()
    dead = {r["boundary"] for r in old if any(x["outcome"] == "program does not start" for x in r.get("runs", []))}
    if a.part == "newest":
        i = near(N - 1, -1); jobs = [("newest", H.names[i] + " " + x[2]["id"], [i], x) for x in new]
    else:
        jobs = []
        for (side, i), X in sorted(T.items(), key=lambda t: t[0][1]):
            x = min(X, key=lambda x: x[:2]); before, at = near(i - 1, -1), near(i, 1); pub = before is not None and at is not None and H.names[i] not in dead
            if pub == (a.part == "published"):
                jobs.append((side, H.names[i], [before, at] if pub else [i - 1, i], x))
    jobs = [j for j in jobs if (j[0], j[1]) not in done or (a.part == "built" and j[1] in dead and not any(r["boundary"] == j[1] and r["part"] == "built" for r in old))]
    print(len(jobs), "to do of", len(T), "boundaries:", collections.Counter(s for s, _ in T), flush=True)
    if a.list:
        return

    def one(j):
        side, name, rel, (split, _, r, f) = j; w = f"{a.work}/{side}-{name.replace('/', '_').replace(' ', '_')}"; shutil.rmtree(w, ignore_errors=True); os.makedirs(w)
        res = dict(part=a.part, side=side, boundary=name, repository=r["id"], file=r["file"], split=split, needs={k: v for k, v in f.items() if k != "tensors"}, runs=[])
        try:
            path = B.prepare(r, f, w)
            for i in rel:
                tag = H.names[i]; p = violations(H.state(i), f)
                if a.part == "built":
                    BB.build(tag, w, a.make_jobs, a.cmake, True)
                x = load(exe_of(f"{w}/{tag}" if a.part == "built" else B.program(tag, w)), path)
                if p == ["tensors"] or "tensors" in p:
                    res["not_created"] = sorted(f["tensors"] - H.state(i)["tensors"].get(f["arch"], frozenset()))[:12]
                if x["outcome"] == "other failure" and (x["exit"] or 0) < 0 and "arch" in p and not re.search("error|assert", x["error"] or "", re.I):
                    x["silent_crash"] = True
                res["runs"].append(dict(release=tag, predicted=p, **x)); shutil.rmtree(f"{w}/{tag}", ignore_errors=True)
            res["exact"] = exact(res["runs"])
        except Exception as e:
            res["skipped"] = f"{type(e).__name__}: {e}"[:300]
        finally:
            shutil.rmtree(w, ignore_errors=True)
        with LOCK, open(out, "a") as o:
            o.write(json.dumps(res).replace(os.path.expanduser("~"), "/Users/USER") + "\n")
        print(side, name, res.get("exact"), res.get("skipped") or [(x["release"], x["outcome"], x.get("kind"), x["predicted"], (x["error"] or "")[:80] if x["outcome"] == "other failure" else "") for x in res["runs"]], flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(one, jobs))


if __name__ == "__main__":
    main()
