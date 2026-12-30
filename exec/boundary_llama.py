#!/usr/bin/env python3
"""Study F: is the inferred floor right to the release? Loads one census file per floor on the floor release and on the nearest earlier published release with another
contract state, with the project's own published macOS arm64 programs. The file on disk has the true header and tensor table; its weights are a hole in a sparse file, so nothing
but the header is downloaded and no model runs. Usage: boundary_llama.py --work DIR [--full]   -> results/boundary_llama.jsonl (one line per load; finished floors are skipped)"""
import argparse, collections, glob, hashlib, json, os, re, shutil, struct, subprocess, sys, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/kg")
from census_headers import get, parse
from contract import History, file_needs, violations
H = History(); KNOWN = frozenset().union(*(s["type"] for s in H.states)); TY = {t["id"]: t for t in map(json.loads, open(f"{ROOT}/data/census_types.jsonl"))}; PROG = {r[0]: r for r in map(json.loads, open(f"{ROOT}/data/llama_programs.jsonl"))}
ERR = [("arch", r"unknown (?:model )?architecture"), ("pre", r"unknown pre-tokenizer type"), ("tokenizer", r"unknown tokenizer"), ("type", r"invalid ggml type|GGML_TYPE_COUNT|bad ggml type|invalid type"),
       ("gguf_version", r"GGUFv1 is no longer|only supports up to version|unsupported file version")]


def table_end(b, p, n):
    """Offset after the n tensor descriptions that start at p, or None if b is too short."""
    for _ in range(n):
        if p + 8 > len(b):
            return None
        p += 8 + struct.unpack_from("<Q", b, p)[0]
        if p + 4 > len(b):
            return None
        p += 4 + 8 * struct.unpack_from("<I", b, p)[0] + 4 + 8
    return p if p <= len(b) else None


def prepare(row, need, work):
    """Sparse copy of the file: header and tensor table, then a hole up to the true size."""
    u = f"https://huggingface.co/{row['id']}/resolve/{row['sha']}/{urllib.parse.quote(row['file'])}"
    for n in (1 << 22, 1 << 24, 1 << 26):
        b = get(u, n); h = parse(b, True); end = table_end(b, h["end"], h["n_tensors"]) if h.get("complete") else None
        if end or len(b) < n:
            break
    if not end:
        raise RuntimeError("tensor table not reached")
    rq = urllib.request.Request(u, headers={"Range": "bytes=0-0"}); size = int(urllib.request.urlopen(rq, timeout=60).headers["Content-Range"].split("/")[1])
    p = f"{work}/{hashlib.sha256(row['id'].encode()).hexdigest()[:12]}.gguf"
    with open(p, "wb") as f:
        f.write(b[:end].replace(b"split.count", b"splix.count")); f.truncate(size)     # a shard is checked on its own; nothing else in the header changes
    return p


def program(tag, work):
    d = f"{work}/{tag}"
    if not os.path.isdir(d):
        _, n, _, u = PROG[tag]; a = f"{work}/{tag}-{n}"; urllib.request.urlretrieve(u, a); os.makedirs(d + ".tmp", exist_ok=True)
        subprocess.run(["tar", "xf", a, "-C", d + ".tmp"], check=True); os.remove(a); os.rename(d + ".tmp", d)
    return d


def load(tag, path, work, full):
    d = program(tag, work); find = lambda *ns: next((p for n in ns for p in glob.glob(f"{d}/**/{n}", recursive=True) if os.path.isfile(p)), None)
    old = find("tokenize") is not None and find("llama-tokenize") is None; exe = find("llama-cli", "main") if full else find("llama-tokenize", "tokenize")
    if not exe:
        return dict(outcome="no program", error=os.listdir(d)[:5])
    cmd = [exe, "-m", path, "-p", "a", "-n", "0", "-c", "32", "-ngl", "0", "--no-warmup"] if full else [exe, path, "a"] if old else [exe, "-m", path, "-p", "a"]
    env = dict(os.environ, DYLD_LIBRARY_PATH=os.path.dirname(exe), LLAMA_ARG_OFFLINE="1"); env.pop("HF_TOKEN", None)
    try:
        r = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL, timeout=120, env=env, cwd=os.path.dirname(exe)); t = (r.stderr + r.stdout).decode("utf8", "replace"); code = r.returncode
        if full and "unknown argument: --no-warmup" in t:           # option newer than the program
            r = subprocess.run([c for c in cmd if c != "--no-warmup"], capture_output=True, stdin=subprocess.DEVNULL, timeout=120, env=env, cwd=os.path.dirname(exe)); t = (r.stderr + r.stdout).decode("utf8", "replace"); code = r.returncode
        if old and "unknown option" in t:                         # the options changed (May 2024) before the program was renamed (June 2024)
            r = subprocess.run([exe, "-m", path, "-p", "a"], capture_output=True, stdin=subprocess.DEVNULL, timeout=120, env=env, cwd=os.path.dirname(exe)); t = (r.stderr + r.stdout).decode("utf8", "replace"); code = r.returncode
    except subprocess.TimeoutExpired:
        return dict(outcome="timeout", error=None)
    for k, rx in ERR:
        m = re.search(r"[^\n]*(?:" + rx + r")[^\n]*", t, re.I)
        if m and code != 0:
            return dict(outcome="contract", kind=k, error=m.group(0)[-200:], exit=code)
    if "Library not loaded" in t:
        return dict(outcome="program does not start", error=re.search(r"Library not loaded[^\n]*", t).group(0)[:120], exit=code)
    e = [l for l in t.split("\n") if re.search(r"error|failed|assert|dyld", l, re.I)]
    return dict(outcome="loaded" if code == 0 else "other failure", error="; ".join(e)[:300] if code else None, exit=code)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--full", action="store_true"); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--limit", type=int); a = ap.parse_args()
    out = f"{ROOT}/results/boundary_llama{'_full' if a.full else ''}.jsonl"; old = [json.loads(l) for l in open(out)] if os.path.exists(out) else []; done = {}
    want = None
    if a.full:
        want = {r["floor"] for r in map(json.loads, open(f"{ROOT}/results/boundary_llama.jsonl")) if r.get("agree") is not True and "runs" in r}
    by = collections.defaultdict(list); sha = {r["id"]: r["sha"] for r in map(json.loads, open(f"{ROOT}/data/census_sample.jsonl"))}
    for l in open(f"{ROOT}/data/census_headers.jsonl"):
        r = json.loads(l); kv = r.get("kv") or {}
        if r.get("error") or not kv.get("general.architecture") or kv["general.architecture"] in ("clip", "imatrix"):
            continue
        f = file_needs(r, TY.get(r["id"]), KNOWN)[0]
        i, st = H.floor(f)
        if st == "open":
            by[H.names[i]].append((bool(re.search(r"-of-\d{5}", r["file"])), hashlib.sha256(r["id"].encode()).hexdigest(), dict(id=r["id"], file=r["file"], sha=sha.get(r["id"]) or "main"), f))
    os.makedirs(a.work, exist_ok=True)

    def one(fl):
        split, _, r, f = min(by[fl], key=lambda x: x[:2]); res = dict(floor=fl, repository=r["id"], file=r["file"], needs=f, split=split, shard_alone=split); i = H.idx[fl]; tmp = None
        if fl not in PROG:
            return dict(res, skipped="no published program at the floor")
        j = next((j for j in range(i - 1, -1, -1) if H.names[j] in PROG and H.rel[j][3] != H.rel[i][3]), None)
        if j is None:
            return dict(res, skipped="no earlier published program")
        res["cause"] = violations(H.state(i - 1), f); work = f"{a.work}/{fl}"; os.makedirs(work, exist_ok=True)
        try:
            tmp = prepare(r, f, work); res["runs"] = []
            for k in (j, i):
                p = violations(H.state(k), f); res["runs"].append(dict(release=H.names[k], predicted=p, **load(H.names[k], tmp, work, a.full)))
            res["agree"] = all(bool(x["predicted"]) == (x["outcome"] == "contract") for x in res["runs"]) and all(x["outcome"] in ("contract", "loaded", "other failure") for x in res["runs"])
        except Exception as e:
            res["skipped"] = f"{type(e).__name__}: {e}"[:160]
        finally:
            shutil.rmtree(work, ignore_errors=True)                        # this floor's own copy of the file and the two programs
        return res
    pick = {fl: min(by[fl], key=lambda x: x[:2]) for fl in by}
    keep = [r for r in old if r["floor"] in pick and pick[r["floor"]][2]["id"] == r["repository"] and pick[r["floor"]][3] == r["needs"] and not (r["split"] and "runs" in r and not r.get("shard_alone"))]   # still the chosen file
    done = {r["floor"] for r in keep}
    with open(out, "w") as o:
        o.writelines(json.dumps(r) + "\n" for r in keep)
    todo = [f for f in sorted(by, key=lambda x: int(x[1:])) if f not in done and (want is None or f in want)]
    todo = todo[:a.limit] if a.limit else todo; print(len(by), "floors;", len(todo), "to do")
    with ThreadPoolExecutor(a.jobs) as ex, open(out, "a") as o:
        for r in ex.map(one, todo):
            o.write(json.dumps(r) + "\n"); o.flush(); print(r["floor"], r.get("skipped") or [(x["release"], x["outcome"], x.get("kind"), x["predicted"], (x["error"] or "")[:70] if x["outcome"] == "other failure" else "") for x in r["runs"]], flush=True)


if __name__ == "__main__":
    main()
