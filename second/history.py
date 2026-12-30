#!/usr/bin/env python3
"""Second reader, step 3: every release of transformers from 4.0.0 on, on every configuration file. Source from the repository, no installation.
Usage: history.py --git tf.git --pypi pypi.json --configs DIR --envs DIR --out DIR [--jobs 6] [--only 5.0.0,...] [--hubs DIR]"""
import argparse, concurrent.futures as F, json, os, re, shutil, subprocess, tempfile
ap = argparse.ArgumentParser(); [ap.add_argument("--" + x, required=True) for x in ("git", "pypi", "configs", "envs", "out")]; ap.add_argument("--jobs", type=int, default=6); ap.add_argument("--only"); ap.add_argument("--hubs", help="directory with one folder per version of huggingface_hub: use the newest one that existed on the day of each 5.x release, instead of the newest permitted today"); a = ap.parse_args()
a.configs = os.path.abspath(a.configs); HERE = os.path.dirname(os.path.abspath(__file__)); num = lambda v: tuple(map(int, v.split(".")))


def releases():
    tags = set(subprocess.run(["git", "-C", a.git, "tag"], capture_output=True, text=True).stdout.split()); R = []
    for k, v in json.load(open(a.pypi))["releases"].items():
        if v and re.fullmatch(r"[\d.]+", k) and num(k) >= (4,) and not any(f["yanked"] for f in v) and "v" + k in tags: R.append((min(f["upload_time"] for f in v), k))
    return [dict(version=k, date=t) for t, k in sorted(R)]


env = lambda v: "e4" if num(v) < (4, 49) else "e45" if num(v) < (5,) else "e5" if num(v) < (5, 18) else "e6"


def hub(r):
    """The newest huggingface_hub in --hubs published before the release; its folder name is DATE_VERSION, without colons, which would split PYTHONPATH."""
    c = sorted((d for d in os.listdir(a.hubs) if d.split("_")[0] <= r["date"][:19].replace(":", "") and num(d.split("_")[1]) < ((2,) if num(r["version"]) < (5, 18) else (3,))), key=lambda d: num(d.split("_")[1])) if a.hubs and num(r["version"]) >= (5,) else []
    return os.path.abspath(f"{a.hubs}/{c[-1]}") if c else None


def one(r):
    v = r["version"]; o = f"{a.out}/{v}.json"
    if os.path.exists(o): return v, "kept"
    t = tempfile.mkdtemp(prefix="tf-")
    try:
        p = subprocess.Popen(["git", "-C", a.git, "archive", "refs/tags/v" + v, "src/transformers"], stdout=subprocess.PIPE); subprocess.run(["tar", "x", "-C", t], stdin=p.stdout, check=True); p.wait()
        q = subprocess.run([f"{a.envs}/{env(v)}/bin/python", f"{HERE}/shadow.py", t], input="\n".join(sorted(f"{a.configs}/{d}" for d in os.listdir(a.configs))), capture_output=True, text=True, cwd=t,
                           env=dict(os.environ, **({"USE_TORCH": "0"} if num(v) < (4, 1) else {"PYTHONPATH": hub(r)} if hub(r) else {})))  # 4.0 imports a name that current torch no longer has
        if q.returncode: return v, "FAILED " + q.stderr[-300:]
        d = json.loads(q.stdout.splitlines()[-1]); assert d["home"].startswith(os.path.realpath(t)), d["home"]; assert not hub(r) or hub(r).endswith("_" + d["hub"]), d["hub"]
        json.dump(dict(r, env=env(v) + (" with " + os.path.basename(hub(r)) if hub(r) else ""), stated=d["version"], huggingface_hub=d["hub"], results={os.path.basename(k): x for k, x in d["results"].items()}), open(o + ".part", "w")); os.replace(o + ".part", o)
        return v, "ok"
    finally: shutil.rmtree(t, ignore_errors=True)


R = releases(); os.makedirs(a.out, exist_ok=True); json.dump(R, open(f"{a.out}/_releases.json", "w"), indent=0); print(len(R), "releases")
if a.only: R = [r for r in R if r["version"] in a.only.split(",")]
with F.ThreadPoolExecutor(a.jobs) as ex:
    for v, s in ex.map(one, R):
        if s not in ("ok", "kept"): print(v, s, flush=True)
