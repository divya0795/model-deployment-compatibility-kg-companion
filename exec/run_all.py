#!/usr/bin/env python3
"""Execute every (artifact, engine release, backend) cell on the Mac Studio. Resumable.

For each base model (largest first): download its artifacts at the pinned commits, run every
cell whose result file is missing, then delete the weights. One JSON result per cell in
RESULTS/<cell_id>.json with the raw stdout/stderr, exit code, wall time and max RSS.

Workers: GPU cells run WORKERS_GPU at a time, CPU cells one at a time with CPU_THREADS threads.
Timings are recorded for RQ4 only; no label depends on them. Peak memory is per process, and a
memory gate (MEM_POOL) admits a cell only while the reserved size of the cells already running
(1.25 x file size + 2 GB each) leaves room for it, so parallel cells cannot push one another into a
real out-of-memory failure. A cell larger than the pool runs alone.

Usage (on the Studio, inside ~/idea4102-work):
  run_all.py --work ~/idea4102-work --companion ~/idea4102/companion [--only-base B] [--limit N]
"""
import argparse, concurrent.futures as cf, hashlib, json, os, random, re, shutil, subprocess, sys, threading, time

TIMEOUT = 900
WORKERS_GPU = 2
CPU_THREADS = 12
MEM_POOL = 30e9  # of the Studio's 36 GB; the rest is left to macOS and the runner


class MemGate:
    def __init__(self, pool):
        self.pool, self.used, self.n, self.cv = pool, 0.0, 0, threading.Condition()

    def __call__(self, need):
        gate = self

        class _Ctx:
            def __enter__(self_):
                with gate.cv:
                    gate.cv.wait_for(lambda: gate.n == 0 or gate.used + need <= gate.pool)
                    gate.used += need
                    gate.n += 1

            def __exit__(self_, *exc):
                with gate.cv:
                    gate.used -= need
                    gate.n -= 1
                    gate.cv.notify_all()
        return _Ctx()


GATE = MemGate(MEM_POOL)


def cell_id(art, rel, backend, rep=0):
    h = hashlib.sha1(f"{art['artifact_id']}|{rel['release_id']}|{backend}".encode()).hexdigest()[:16]
    return f"{h}" + (f"_r{rep}" if rep else "")


def sh(cmd, timeout, env=None):
    t0 = time.time()
    try:
        p = subprocess.run(["/usr/bin/time", "-l"] + cmd, capture_output=True, text=True,
                           timeout=timeout, env=env, errors="replace")
        rc, out, err, to = p.returncode, p.stdout, p.stderr, False
    except subprocess.TimeoutExpired as e:
        rc, to = -9, True
        out = (e.stdout or b"").decode("utf8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = ((e.stderr or b"").decode("utf8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or "")) + "\nTIMEOUT"
    m = re.search(r"(\d+)\s+maximum resident set size", err)
    return dict(exit_code=rc, timed_out=to, stdout=out[-200000:], stderr=err[-400000:],
                wall_s=round(time.time() - t0, 2), max_rss=int(m.group(1)) if m else None)


def run_cell(work, comp, art, rel, backend, path, text):
    if rel["engine"] == "llama.cpp":
        b = f"{work}/bin/{rel['built_tag']}-{'metal' if backend == 'gpu' else 'cpu'}/llama-perplexity"
        cmd = [b, "-m", path, "-f", text, "-c", "2048", "--chunks", "3", "-b", "512"]
        cmd += ["-ngl", "99"] if backend == "gpu" else ["-ngl", "0", "-t", str(CPU_THREADS)]
        cmd += rel.get("ppl_args", [])  # e.g. ["-lv", "4"] where buffer sizes are logged only at INFO
        env = dict(os.environ)
    else:
        py = f"{work}/envs/{rel['env']}/bin/python"
        cmd = [py, f"{comp}/exec/run_mlx.py", "--model", path, "--text", text, "--device", backend,
               "--ctx", "2048", "--chunks", "3"]
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    r = sh(cmd, TIMEOUT, env)
    r.update(cmd=cmd, engine=rel["engine"], release_id=rel["release_id"], backend=backend,
             artifact_id=art["artifact_id"], host=os.uname().nodename, finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    return r


def download(art, dest):
    from huggingface_hub import hf_hub_download, snapshot_download
    if art["format"] == "gguf":
        paths = [hf_hub_download(art["repo"], f, revision=art["sha"], cache_dir=dest) for f in art["files"]]
        return sorted(paths)[0]
    return snapshot_download(art["repo"], revision=art["sha"], cache_dir=dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--companion", required=True)
    ap.add_argument("--only-base")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--repeat-share", type=float, default=0.05)
    a = ap.parse_args()
    work, comp = os.path.expanduser(a.work), os.path.expanduser(a.companion)
    res = f"{work}/results/runs"
    os.makedirs(res, exist_ok=True)
    arts = [json.loads(l) for l in open(f"{comp}/data/artifacts.jsonl")]
    rels = [json.loads(l) for l in open(f"{work}/releases_built.jsonl") if json.loads(l).get("usable")]
    text = f"{comp}/data/eval_text.txt"
    bases = sorted({x["base"] for x in arts}, key=lambda b: -sum(x["size"] for x in arts if x["base"] == b))
    if a.only_base:
        bases = [a.only_base]
    log = open(f"{work}/results/run_all.log", "a")
    say = lambda *x: (print(*x, flush=True), print(time.strftime("%m-%d %H:%M"), *x, file=log, flush=True))
    n_done = 0
    for base in bases:
        mine = [x for x in arts if x["base"] == base]
        todo = []
        for art in mine:
            for rel in rels:
                if rel["format"] != art["format"]:
                    continue
                for backend in (("gpu", "cpu") if rel["engine"] == "llama.cpp" else ("gpu",)):
                    reps = [0]
                    if int(cell_id(art, rel, backend), 16) % 10000 < a.repeat_share * 10000:
                        reps += [1, 2]  # label-stability sample, chosen by hash (seed-free, resumable)
                    for rep in reps:
                        cid = cell_id(art, rel, backend, rep)
                        if not os.path.exists(f"{res}/{cid}.json"):
                            todo.append((cid, art, rel, backend, rep))
        if not todo:
            continue
        say(f"base {base}: {len(todo)} cells")
        dl = f"{work}/models/{hashlib.sha1(base.encode()).hexdigest()[:10]}"
        paths = {}
        for art in mine:
            if any(t[1] is art for t in todo):
                try:
                    paths[art["artifact_id"]] = download(art, dl)
                except Exception as e:
                    say(f"  download failed {art['artifact_id']}: {e}")
                    with open(f"{work}/results/download_failures.jsonl", "a") as f:
                        f.write(json.dumps(dict(artifact_id=art["artifact_id"], error=str(e)[:500])) + "\n")

        def go(t):
            cid, art, rel, backend, rep = t
            if art["artifact_id"] not in paths:
                return
            with GATE(1.25 * art["size"] + 2e9):
                r = run_cell(work, comp, art, rel, backend, paths[art["artifact_id"]], text)
            r.update(cell_id=cid, repeat=rep)
            with open(f"{res}/{cid}.json.part", "w") as f:
                json.dump(r, f)
            os.replace(f"{res}/{cid}.json.part", f"{res}/{cid}.json")

        gpu = [t for t in todo if t[3] == "gpu"]
        cpu = [t for t in todo if t[3] == "cpu"]
        with cf.ThreadPoolExecutor(WORKERS_GPU + 1) as ex:
            futs = [ex.submit(lambda ts: [go(t) for t in ts], gpu[i::WORKERS_GPU]) for i in range(WORKERS_GPU)]
            futs.append(ex.submit(lambda ts: [go(t) for t in ts], cpu))
            for f in futs:
                f.result()
        shutil.rmtree(dl, ignore_errors=True)
        n_done += len(todo)
        say(f"  done {base}; total cells this session {n_done}")
        if a.limit and n_done >= a.limit:
            break
    say("ALL DONE")


if __name__ == "__main__":
    main()
