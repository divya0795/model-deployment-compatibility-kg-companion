#!/usr/bin/env python3
"""Second reader, step 5 (test Y): the predictions against real installations from PyPI, with the dependencies that were current on the day after each release.
installs.py --plan                                   -> data/transformers_plan.jsonl (committed before any installation)
installs.py --run --configs DIR --work DIR --uv UV   -> results/transformers_installs.jsonl (resumable, one environment per release, removed after use)"""
import argparse, collections, concurrent.futures as F, datetime as D, json, os, random, re, shutil, subprocess, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/second"); PLAN = f"{ROOT}/data/transformers_plan.jsonl"; OUT = f"{ROOT}/results/transformers_installs.jsonl"
ap = argparse.ArgumentParser(); ap.add_argument("--plan", action="store_true"); ap.add_argument("--run", action="store_true"); [ap.add_argument("--" + x) for x in ("configs", "work", "uv")]; ap.add_argument("--jobs", type=int, default=3); a = ap.parse_args()
num = lambda v: tuple(map(int, v.split(".")))


def plan():
    import analyse as A
    R, S, V = A.load(); n = len(R); name = [r["version"] for r in R]; I = {f: A.intervals(V[f]) for f in V}; P = []
    def add(part, f, i, role, group):
        x = V[f][i]; P.append(dict(part=part, group=group, file=f, repository=S[f]["id"], role=role, release=name[i], date=R[i]["date"][:10], predicted=x[0], kind=A.kind(x), error=x[1] if x[0] != "loads" else None, line=x[4] if x[0] != "loads" else None))
    op = sorted(f for f in S if S[f]["random"] and I[f] and I[f][-1][1] == n - 1)
    for f in sorted(random.Random(4102).sample(op, 300)):
        lo = I[f][-1][0]; add("Y1", f, lo, "floor", f)
        if lo: add("Y1", f, lo - 1, "before", f)
    seen = set()
    for f in sorted(S, key=lambda f: (S[f]["createdAt"], f)):
        for k, (x, b) in enumerate(I[f]):
            if b == n - 1: continue
            o = V[f][b + 1]; g = f"{name[b + 1]} {o[3].split(':')[0]} {o[4]}"
            if g not in seen: seen.add(g); add("Y2", f, b, "before loss", g); add("Y2", f, b + 1, "loss", g)
            if k + 1 < len(I[f]):
                j = I[f][k + 1][0]; o = V[f][j - 1]; g = f"repair {name[j]} {o[3].split(':')[0]} {o[4]}"
                if g not in seen: seen.add(g); add("Y2", f, j - 1, "before repair", g); add("Y2", f, j, "repair", g)
    # Y3 (added after Y1 and Y2 had run): every file whose own stamp names a release that refuses it, on that release and on its floor.
    num3 = lambda v: tuple(map(int, re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", v).groups(default=0))); at = {num3(v): i for i, v in enumerate(name)}
    for f in sorted(S):
        s = S[f].get("stamp")
        if I[f] and I[f][-1][1] == n - 1 and isinstance(s, str) and re.match(r"\d+\.\d+", s) and num3(s) in at and V[f][at[num3(s)]][0] != "loads": add("Y3", f, at[num3(s)], "stamp", f); add("Y3", f, I[f][-1][0], "floor", f)
    with open(PLAN, "w") as h: [h.write(json.dumps(p) + "\n") for p in P]
    print(collections.Counter((p["part"], p["role"], p["predicted"]) for p in P), len({p["release"] for p in P}), "releases")


def one(v, date, files):
    py = "3.9" if num(v) < (4, 30) else "3.10" if num(v) < (4, 48) else "3.12"; e = f"{a.work}/{v}"; shutil.rmtree(e, ignore_errors=True); day = str(D.date.fromisoformat(date) + D.timedelta(2)); note = "as published"
    subprocess.run([a.uv, "venv", "-q", "--python", py, e], check=True); P = f"{e}/bin/python"
    base = [a.uv, "pip", "install", "-q", "--python", P, "--only-binary", "tokenizers", "--only-binary", "torch", "--only-binary", "numpy", "--only-binary", "safetensors"]
    extra = ["setuptools"] if num(v) < (4, 20) else []  # torch 1.10 imports it without declaring it
    q = subprocess.run(base + ["--exclude-newer", day, f"transformers=={v}", "torch"] + extra, capture_output=True, text=True); env = dict(os.environ)
    if q.returncode:
        # No wheel of the pinned tokenizers for this machine: install the published wheel of transformers with a later tokenizers.
        note = "tokenizers relaxed"; o = f"{a.work}/{v}.override"; open(o, "w").write("tokenizers>=0.11\n"); env["RELAXED"] = "1"
        q = subprocess.run(base + ["--exclude-newer", max(day, "2022-09-01"), "--override", o, f"transformers=={v}", "torch"] + extra, capture_output=True, text=True)
        if q.returncode: return [dict(release=v, file=f, environment="failed", observed=None, error=q.stderr[-300:]) for f in files]
    if num(v) < (4, 1): env["USE_TORCH"] = "0"  # 4.0 imports a name that no torch for this machine has
    code = "import os,sys,types\nif os.environ.get('RELAXED'):\n    m=sys.modules['transformers.dependency_versions_check']=types.ModuleType('x'); m.dep_version_check=lambda *a,**k:None\nsys.argv=['x']\nexec(compile(open(%r).read(),'shadow.py','exec'))" % f"{ROOT}/second/shadow.py"
    r = subprocess.run([P, "-c", code], input="\n".join(f"{a.configs}/{f}" for f in files), capture_output=True, text=True, env=env, cwd=e); w = subprocess.run([a.uv, "pip", "freeze", "--python", P], capture_output=True, text=True).stdout.split()
    vers = [x for x in w if x.split("==")[0] in ("transformers", "torch", "huggingface-hub", "tokenizers")]; shutil.rmtree(e, ignore_errors=True)
    if r.returncode: return [dict(release=v, file=f, environment=note, versions=vers, observed=None, error=r.stderr[-300:]) for f in files]
    d = json.loads(r.stdout.splitlines()[-1])["results"]; d = {k: [re.sub(r"/\S*?/site-packages/", "", str(y)).replace(a.configs, "") for y in x] for k, x in d.items()}; return [dict(release=v, file=os.path.basename(k), environment=note, versions=vers, observed=x) for k, x in d.items()]


if a.plan: plan()
if a.run:
    a.configs, a.work = map(os.path.abspath, (a.configs, a.work)); os.makedirs(a.work, exist_ok=True); done = {(r["release"], r["file"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set(); T = collections.defaultdict(set); when = {}
    for p in map(json.loads, open(PLAN)):
        when[p["release"]] = p["date"]
        if (p["release"], p["file"]) not in done: T[p["release"]].add(p["file"])
    with F.ThreadPoolExecutor(a.jobs) as ex, open(OUT, "a") as h:
        for x in F.as_completed([ex.submit(one, v, when[v], sorted(fs)) for v, fs in sorted(T.items(), key=lambda z: num(z[0]))]):
            for r in x.result(): h.write(json.dumps(r) + "\n")
            h.flush(); r = x.result()[0]; print(r["release"], r["environment"], len(x.result()), (r.get("error") or "")[-160:].replace("\n", " "), flush=True)
