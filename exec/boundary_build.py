#!/usr/bin/env python3
"""Study F, extension: the floors without a usable published macOS program. Builds the floor release and the release directly before it from the project's source (CPU only) and loads the
chosen census file as boundary_llama.py does. Usage: boundary_build.py --work DIR [--jobs N] [--make-jobs M] [--cmake PATH]   -> results/boundary_build.jsonl"""
import argparse, json, os, re, shutil, subprocess, sys, tarfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import boundary_llama as B
from contract import violations
H, ROOT = B.H, B.ROOT; PASSED = re.compile(r"llama_new_context|llama_context:|system_info|compute buffer")   # after the tensors are loaded

CONTROL = next(dict(id=r["id"], file=r["file"], sha=r.get("sha") or "main") for r in map(json.loads, open(f"{ROOT}/data/census_headers.jsonl")) if r["id"] == "0xdecentparadox/sidekick")   # architecture llama, known since b1046


def build(tag, work, n, cmake, full):
    """Source of the release's commit -> its tokenizer program, or main where there is none."""
    d = f"{work}/{tag}"; sha = H.rel[H.idx[tag]][2]; a = d + ".tar.gz"; urllib.request.urlretrieve(f"https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{sha}", a)
    with tarfile.open(a) as t:
        t.extractall(d + ".src")
    os.remove(a); s = f"{d}.src/{os.listdir(d + '.src')[0]}"; mk = open(f"{s}/Makefile").read() if os.path.exists(f"{s}/Makefile") else ""; mk = "" if "ifndef LLAMA_MAKEFILE" in mk else mk     # deprecated: CMake
    target = next((t for t in (("llama-cli", "main") if full else ("llama-tokenize", "tokenize", "main")) if re.search(rf"^{t}:", mk, re.M)), None); num = str(int(tag[1:])); os.makedirs(d, exist_ok=True)
    if target:
        r = subprocess.run(["make", f"-j{n}", target, "LLAMA_NO_METAL=1", "GGML_NO_METAL=1", "LLAMA_NO_ACCELERATE=1", "GGML_NO_ACCELERATE=1", f"BUILD_NUMBER={num}"], cwd=s, capture_output=True, text=True, errors="replace"); exe = f"{s}/{target}"
    else:
        target = ("llama-completion" if os.path.isdir(f"{s}/tools/completion") else "llama-cli") if full else "llama-tokenize"
        r = subprocess.run([cmake, "-B", "bld", "-DGGML_METAL=OFF", "-DGGML_BLAS=OFF", "-DGGML_ACCELERATE=OFF", "-DBUILD_SHARED_LIBS=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_SERVER=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DCMAKE_BUILD_TYPE=Release"], cwd=s, capture_output=True, text=True, errors="replace")
        r = subprocess.run([cmake, "--build", "bld", f"-j{n}", "--target", target], cwd=s, capture_output=True, text=True, errors="replace") if r.returncode == 0 else r; exe = f"{s}/bld/bin/{target}"
    if not os.path.exists(exe):
        raise RuntimeError(f"{tag} does not compile: " + " | ".join(l for l in (r.stderr + r.stdout).split("\n") if "error" in l.lower())[:300])
    shutil.copy(exe, d); shutil.rmtree(d + ".src")
    return target


def load_main(exe, path):
    """main has no vocabulary-only mode: read its log and stop it when the tensors are loaded."""
    p = subprocess.Popen([exe, "-m", path, "-p", "a", "-n", "0", "-c", "32"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=os.path.dirname(exe)); t = ""; t0 = time.time()
    for l in p.stdout:
        t += l.decode("utf8", "replace")
        if PASSED.search(t):
            p.kill(); p.wait(); return dict(outcome="loaded", error=None, exit=None, stopped_at="tensors loaded")
        if time.time() - t0 > 120:
            p.kill(); break
    code = p.wait()
    for k, rx in B.ERR:
        m = re.search(r"[^\n]*(?:" + rx + r")[^\n]*", t, re.I)
        if m and code != 0:
            return dict(outcome="contract", kind=k, error=m.group(0)[-200:], exit=code)
    return dict(outcome="loaded" if code == 0 else "other failure", error=("; ".join(l for l in t.split("\n") if re.search(r"error|failed|assert", l, re.I)) or t[-200:])[:300], exit=code)


def evaluate(exe, path):
    """One token on the zero weights, CPU: what a release does with a file whose new tensor type it did not refuse."""
    try:
        r = subprocess.run([exe, "-m", path, "-p", "a", "-n", "1", "-c", "32", "-ngl", "0"], capture_output=True, stdin=subprocess.DEVNULL, timeout=150, cwd=os.path.dirname(exe)); t = (r.stderr + r.stdout).decode("utf8", "replace")
    except subprocess.TimeoutExpired:
        return dict(exit="timeout", error=None)
    return dict(exit=r.returncode, error="; ".join(l[-200:] for l in t.split("\n") if re.search(r"error|failed|assert|fatal", l, re.I))[:300] or None)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--jobs", type=int, default=3); ap.add_argument("--make-jobs", type=int, default=3); ap.add_argument("--cmake", default="cmake"); ap.add_argument("--only"); a = ap.parse_args(); os.makedirs(a.work, exist_ok=True)
    out = f"{ROOT}/results/boundary_build.jsonl"; done = {json.loads(l)["floor"] for l in open(out)} if os.path.exists(out) else set(); sha = {r["id"]: r["sha"] for r in map(json.loads, open(f"{ROOT}/data/census_sample.jsonl"))}
    todo = [r for r in map(json.loads, open(f"{ROOT}/results/boundary_llama.jsonl")) if ("runs" not in r or any(x["outcome"] == "program does not start" for x in r["runs"])) and r["floor"] not in done and (not a.only or r["floor"] in a.only.split(","))]

    def one(r):
        fl = r["floor"]; i = H.idx[fl]; w = f"{a.work}/{fl}"; shutil.rmtree(w, ignore_errors=True); os.makedirs(w); f = r["needs"]
        res = dict(floor=fl, repository=r["repository"], file=r["file"], needs=f, split=r["split"], cause=violations(H.state(i - 1), f), runs=[])
        try:
            path = B.prepare(dict(id=r["repository"], file=r["file"], sha=sha.get(r["repository"]) or "main"), f, w)
            for full in (False, True):                                    # vocabulary only; the full load where that disagrees
                runs = []
                for k in (i - 1, i):
                    tag = H.names[k]; t = build(tag, w, a.make_jobs, a.cmake, full); x = load_main(f"{w}/{tag}/{t}", path) if t in ("main", "llama-cli") else B.load(tag, path, w, False)
                    if x["outcome"] == "other failure" and (x["exit"] or 0) < 0 and "arch" in violations(H.state(k), f) and not re.search("error|assert", x["error"] or "", re.I):
                        c = f"{w}/control"; os.makedirs(c, exist_ok=True); g = B.prepare(CONTROL, None, c)     # a silent crash: does the same program load an architecture it knows?
                        y = load_main(f"{w}/{tag}/{t}", g) if t in ("main", "llama-cli") else B.load(tag, g, w, False); x["control"] = y["outcome"]
                        if y["outcome"] == "loaded":
                            x.update(outcome="contract", kind="crash at the unknown architecture")
                    runs.append(dict(release=tag, program=t, predicted=violations(H.state(k), f), **x))
                if full:
                    res["vocabulary_only"] = res["runs"]
                res["runs"] = runs; o = [x["outcome"] for x in runs]
                if bool(runs[0]["predicted"]) == (o[0] != "loaded") and o[1] != "contract" or runs[0]["program"] == "main":
                    break
            res["exact"] = (o[0] == "contract" or (o[0] == "other failure" and res["cause"] == ["gguf_version"])) and o[1] != "contract" and not (o[1] == "other failure" and res["cause"] == ["gguf_version"])
            if not res["exact"] and res["cause"] == ["type"]:
                res["evaluated"] = {x["release"]: evaluate(f"{w}/{x['release']}/{x['program']}", path) for x in res["runs"]}
        except Exception as e:
            res["skipped"] = f"{type(e).__name__}: {e}"[:400]
        finally:
            shutil.rmtree(w, ignore_errors=True)
        return res
    with ThreadPoolExecutor(a.jobs) as ex, open(out, "a") as o:
        for r in ex.map(one, todo):
            s = json.dumps(r).replace(os.path.expanduser("~"), "/Users/USER"); o.write(s + "\n"); o.flush(); print(r["floor"], r.get("exact"), r.get("skipped") or [(x["release"], x["program"], x["outcome"], x.get("kind"), (x["error"] or "")[:90]) for x in r["runs"]], flush=True)


if __name__ == "__main__":
    main()
