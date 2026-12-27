#!/usr/bin/env python3
"""Build / install every sampled engine release on the Mac Studio and smoke-test it.

llama.cpp: a detached git worktree per tag; two builds (Metal on, Metal off) of llama-perplexity.
mlx-lm:    a venv per stack, `uv pip install --exclude-newer <sample date>` so every dependency
           resolves as it did on that day.
Smoke test: TinyLlama-1.1B Q4_K_M GGUF / Qwen2-0.5B-Instruct 4-bit MLX must produce a finite perplexity on the GPU
backend. A release that fails to build/install, or fails the smoke test, is replaced by the next
release that passes (llama.cpp: next tags; mlx-lm: next PyPI versions on or before the next sample
date), per study_design.md. Substitutions are written to releases_built.jsonl.

Usage: setup_engines.py --work ~/idea4102-work --companion ~/idea4102/companion --llama-src URL_OR_PATH
"""
import argparse, csv, json, os, re, subprocess, sys, time

# Smoke models predate every sampled release (2023-12 / 2024-06) and use formats all of them read.
SMOKE_GGUF = ("TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF", "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf")
SMOKE_MLX = "mlx-community/Qwen2-0.5B-Instruct-4bit"
UV = os.path.expanduser("~/.local/bin/uv")


def run(cmd, log, cwd=None, timeout=3600, env=None):
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        try:
            p = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout, env=env)
            return p.returncode
        except subprocess.TimeoutExpired:
            f.write("TIMEOUT\n")
            return -9


def build_llama(work, src, tag, log):
    tree = f"{work}/trees/{tag}"
    if not os.path.isdir(tree):
        if run(["git", "-C", src, "worktree", "add", "--detach", "--force", tree, f"refs/tags/{tag}"], log):
            return False
    ok = True
    for var, metal in (("metal", "ON"), ("cpu", "OFF")):
        out = f"{work}/bin/{tag}-{var}"
        if os.path.exists(f"{out}/llama-perplexity"):
            continue
        bd = f"{tree}/build-{var}"
        args = ["cmake", "-S", tree, "-B", bd, "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_CURL=OFF",
                "-DBUILD_SHARED_LIBS=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_SERVER=OFF",
                f"-DGGML_METAL={metal}", f"-DLLAMA_METAL={metal}", "-DGGML_METAL_EMBED_LIBRARY=ON",
                "-DLLAMA_METAL_EMBED_LIBRARY=ON", "-DGGML_NATIVE=ON"]
        if run(args, log) or run(["cmake", "--build", bd, "-j", "16", "--target", "llama-perplexity"], log):
            ok = False
            continue
        os.makedirs(out, exist_ok=True)
        found = [os.path.join(r, "llama-perplexity") for r, _, fs in os.walk(bd) if "llama-perplexity" in fs]
        if not found:
            ok = False
            continue
        subprocess.run(["cp", found[0], f"{out}/llama-perplexity"])
    return ok and all(os.path.exists(f"{work}/bin/{tag}-{v}/llama-perplexity") for v in ("metal", "cpu"))


def install_mlx(work, env, lm, core, date, log):
    d = f"{work}/envs/{env}"
    if os.path.exists(f"{d}/.ok"):
        return True
    if run([UV, "venv", "--python", "3.12", d], log):
        return False
    pk = [f"mlx-lm=={lm}", f"mlx=={core}"]
    rc = run([UV, "pip", "install", "--python", f"{d}/bin/python", "--exclude-newer",
              f"{date}T23:59:59Z", *pk], log)
    if rc:
        return False
    open(f"{d}/.ok", "w").write(f"{lm} {core} {date}\n")
    return True


def smoke(work, comp, rel, paths, log):
    text = f"{comp}/data/eval_text.txt"
    if rel["engine"] == "llama.cpp":
        cmd = [f"{work}/bin/{rel['built_tag']}-metal/llama-perplexity", "-m", paths["gguf"], "-f", text,
               "-c", "512", "--chunks", "1", "-ngl", "99"] + rel.get("ppl_args", [])
    else:
        cmd = [f"{work}/envs/{rel['env']}/bin/python", f"{comp}/exec/run_mlx.py", "--model", paths["mlx"],
               "--text", text, "--device", "gpu", "--ctx", "512", "--chunks", "1"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, errors="replace")
    with open(log, "a") as f:
        f.write(f"\n$ SMOKE {' '.join(cmd)}\nrc={p.returncode}\n{p.stderr[-4000:]}\n{p.stdout[-2000:]}\n")
    ok = p.returncode == 0 and bool(re.search(r"Final estimate: PPL = [0-9]|RESULT:\{\"ppl\": [0-9]", p.stdout + p.stderr))
    wss = re.search(r"recommendedMaxWorkingSetSize\s*=\s*([0-9.]+)\s*MB", p.stderr)
    return ok, (float(wss.group(1)) if wss else None)


def pypi_versions(pkg):
    import urllib.request
    from packaging.version import Version
    d = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/{pkg}/json", timeout=60))
    out = []
    for v, fs in d["releases"].items():
        if fs and not Version(v).is_prerelease:
            out.append((min(f["upload_time"] for f in fs)[:10], Version(v), v))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--companion", required=True)
    ap.add_argument("--llama-src", required=True)
    a = ap.parse_args()
    work, comp = os.path.expanduser(a.work), os.path.expanduser(a.companion)
    for d in ("trees", "bin", "envs", "logs", "smoke"):
        os.makedirs(f"{work}/{d}", exist_ok=True)
    src = f"{work}/llama.cpp"
    if not os.path.isdir(src):
        subprocess.run(["git", "clone", "--quiet", a.llama_src, src], check=True)
        subprocess.run(["git", "-C", src, "fetch", "--quiet", "--tags",
                        "https://github.com/ggml-org/llama.cpp.git"], check=False)
    from huggingface_hub import hf_hub_download, snapshot_download
    paths = dict(gguf=hf_hub_download(*SMOKE_GGUF, cache_dir=f"{work}/smoke"),
                 mlx=snapshot_download(SMOKE_MLX, cache_dir=f"{work}/smoke"))
    rows = list(csv.DictReader(open(f"{comp}/data/releases.csv")))
    dates = sorted({r["sample_date"] for r in rows})
    tags = subprocess.run(["git", "-C", src, "for-each-ref", "--sort=creatordate",
                           "--format=%(refname:short) %(creatordate:short)", "refs/tags"],
                          capture_output=True, text=True).stdout.split("\n")
    tags = [t.split() for t in tags if re.match(r"b\d+ ", t)]
    lm_vers, core_vers = pypi_versions("mlx-lm"), pypi_versions("mlx")
    out = open(f"{work}/releases_built.jsonl", "w")
    for r in rows:
        log = f"{work}/logs/setup_{r['engine']}_{r['release']}.log"
        rec = dict(r, format="gguf" if r["engine"] == "llama.cpp" else "mlx", tried=[], usable=False)
        nxt = next((d for d in dates if d > r["sample_date"]), "2099-01-01")
        if r["engine"] == "llama.cpp":
            i = next(k for k, t in enumerate(tags) if t[0] == r["release"])
            for t, tdate in tags[i:i + 40]:
                if tdate >= nxt:
                    break
                rec["tried"].append(t)
                rec["built_tag"] = t
                rec["release_id"] = f"llama.cpp@{t}"
                if build_llama(work, src, t, log):
                    h = subprocess.run([f"{work}/bin/{t}-metal/llama-perplexity", "--help"],
                                       capture_output=True, text=True, errors="replace")
                    htxt = h.stdout + h.stderr
                    # only builds whose help lists the short flag accept it ("-lv,   --verbosity, --log-verbosity N");
                    # b3269's "--verbosity N" is a different, older option
                    rec["ppl_args"] = ["-lv", "4"] if re.search(r"(^|\s)-lv[,\s]", htxt) else []
                    rec["auto_fit"] = "--fit" in htxt or "params_fit" in htxt
                    ok, wss = smoke(work, comp, rec, paths, log)
                    rec["smoke_ok"], rec["wss_mb"] = ok, wss
                    if ok:
                        rec["usable"] = True
                        break
        else:
            cands = [(d, v) for d, _, v in lm_vers if r["release_date"] <= d < nxt]
            for d, v in cands[:6]:
                core = r["mlx_core"] if v == r["release"] else None
                if core is None:  # newest core allowed on that date (resolver decides)
                    core = ""
                env = f"mlxlm-{v}-{r['sample_date']}"
                rec["tried"].append(v)
                rec.update(env=env, release_id=f"mlx-lm@{v}+mlx@{core or 'resolved'}")
                if core:
                    ok_inst = install_mlx(work, env, v, core, r["sample_date"], log)
                else:
                    ok_inst = run([UV, "venv", "--python", "3.12", f"{work}/envs/{env}"], log) == 0 and \
                        run([UV, "pip", "install", "--python", f"{work}/envs/{env}/bin/python", "--exclude-newer",
                             f"{max(d, r['sample_date'])}T23:59:59Z", f"mlx-lm=={v}"], log) == 0
                if ok_inst:
                    ok, _ = smoke(work, comp, rec, paths, log)
                    rec["smoke_ok"] = ok
                    if ok:
                        rec["usable"] = True
                        rec["installed"] = subprocess.run(
                            [f"{work}/envs/{env}/bin/python", "-m", "pip", "freeze"] if os.path.exists(f"{work}/envs/{env}/bin/pip")
                            else [UV, "pip", "freeze", "--python", f"{work}/envs/{env}/bin/python"],
                            capture_output=True, text=True).stdout
                        break
        rec["substituted"] = rec["usable"] and rec["tried"][-1] != r["release"]
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print(r["engine"], r["release"], "->", rec.get("release_id"), "usable" if rec["usable"] else "UNUSABLE",
              rec["tried"], flush=True)
    # Device facts for the OOM budget (study_design.md, Labels): Metal working-set limit and RAM.
    out.close()
    envs = [json.loads(l) for l in open(f"{work}/releases_built.jsonl")]
    envs = [e for e in envs if e.get("env") and e.get("usable")]
    if envs:
        py = f"{work}/envs/{envs[-1]['env']}/bin/python"
        code = ("import json, mlx.core as mx; f = getattr(mx, 'device_info', None) or mx.metal.device_info;"
                " print(json.dumps({k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in f().items()}))")
        p = subprocess.run([py, "-c", code], capture_output=True, text=True)
        info = json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else {"error": p.stderr[-500:]}
        info["hw_memsize"] = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
        if "max_recommended_working_set_size" in info:
            info["wss_fraction"] = info["max_recommended_working_set_size"] / info["hw_memsize"]
        json.dump(info, open(f"{work}/device.json", "w"), indent=1)
        print("device", info, flush=True)


if __name__ == "__main__":
    main()
