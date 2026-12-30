#!/usr/bin/env python3
"""llama.cpp commit embedded by each release of applications that ship the engine (contract_study_design.md, D).
Reads the pin of every release tag from the application's repository (bare, blob-less clones) and resolves it to an
upstream commit. For Ollama it also lists the architectures its own engine registers at that tag.
Usage: app_pins.py --apps DIR --llama-repo PATH --out data/app_pins.jsonl
"""
import argparse, json, re, subprocess
from concurrent.futures import ThreadPoolExecutor

APPS = {"llama-cpp-python": r"v\d+\.\d+\.\d+", "ollama": r"v\d+\.\d+\.\d+", "LocalAI": r"v\d+\.\d+\.\d+",
        "LLamaSharp": r"v?\d+\.\d+\.\d+", "llama.rn": r"v\d+\.\d+\.\d+", "llamafile": r"v?\d+\.\d+(\.\d+)?"}


def g(repo, *a):
    r = subprocess.run(["git", "-C", repo, *a], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ""


def pin(app, repo, t):
    for path in ("vendor/llama.cpp", "llama.cpp", "llm/llama.cpp"):
        m = re.match(r"160000 commit ([0-9a-f]{40})", g(repo, "ls-tree", t, path))
        if m:
            return m.group(1), "submodule"
    if app == "ollama":
        tree = g(repo, "ls-tree", t, "LLAMA_CPP_VERSION", "Makefile.sync", "llama/vendoring", "llama/README.md")
        for f, rx in (("LLAMA_CPP_VERSION", r"(b\d+|[0-9a-f]{7,40})"), ("Makefile.sync", r"FETCH_HEAD=([0-9a-f]{7,40})"),
                      ("llama/vendoring", r"LLAMACPP_BASE_COMMIT=([0-9a-f]{7,40})")):
            if f in tree:
                m = re.search(rx, g(repo, "show", f"{t}:{f}"))
                if m:
                    return m.group(1), f
    if app == "LocalAI":
        for f in ("backend/cpp/llama-cpp/Makefile", "Makefile"):
            m = re.search(r"^(?:CPP)?LLAMA_VERSION\??=\s*([0-9a-f]{7,40})", g(repo, "show", f"{t}:{f}"), re.M)
            if m:
                return m.group(1), f
    return None, None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--apps", required=True); ap.add_argument("--llama-repo", required=True)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    out = open(a.out, "w")
    for app, rx in APPS.items():
        repo = f"{a.apps}/{app}.git"
        tags = [l.split() for l in g(repo, "for-each-ref", "--sort=creatordate", "--format=%(refname:strip=2) %(creatordate:iso-strict)", "refs/tags").splitlines()]
        tags = [(t, d) for t, d in tags if re.fullmatch(rx, t) and d >= "2023-08-24"]

        def one(td):
            t, d = td; c, src = pin(app, repo, t); up = ""
            if c:
                up = g(a.llama_repo, "log", "-1", "--format=%H %cI", c if c[0] != "b" or not c[1:].isdigit() else f"refs/tags/{c}").strip()
                if up and subprocess.run(["git", "-C", a.llama_repo, "merge-base", "--is-ancestor", up.split()[0], "refs/tags/b13719"]).returncode and up.split()[1] < "2026-12-25":
                    up = ""
            own, padd, pre_off = [], [], False
            if app == "ollama":
                pf = [x for x in g(repo, "ls-tree", "-r", "--name-only", t, "--", "llm/patches", "llama/patches", "llama/compat").split("\n")
                      if re.search(r"\.(patch|diff)$", x)]
                txt = "\n".join(g(repo, "show", f"{t}:{x}") for x in pf if re.search(r"tokenizer|solar|mllama|phi|qwen|gemma|laguna|hooks|support", x))
                padd = sorted(set(re.findall(r'^\+\s*\{\s*LLM_ARCH_[A-Z0-9_]+\s*,\s*"([^"]+)"', txt, re.M)))
                pre_off = bool(re.search(r"^-\s*throw std::runtime_error\(format\(\"unknown pre-tokenizer", txt, re.M))
                own = sorted(set(re.findall(r'model\.Register\(\s*"([^"]+)"', g(repo, "grep", "-h", "model.Register(", t, "--", "model/models"))))
            return dict(app=app, release=t, date=d, pin=c, pin_source=src, commit=up.split()[0] if up else None,
                        commit_date=up.split()[1] if up else None, own_engine=own, patched_arch=padd, pre_unchecked=pre_off)
        with ThreadPoolExecutor(6) as ex:
            rs = list(ex.map(one, tags))
        for r in rs:
            out.write(json.dumps(r, sort_keys=True) + "\n")
        w = [r for r in rs if r["date"] >= "2024-07"]
        print(app, len(rs), "releases;", sum(bool(r["commit"]) for r in rs), "with an upstream pin; since 2024-07:", len(w), sum(bool(r["commit"]) for r in w),
              "first unpinned:", [r["release"] for r in w if not r["commit"]][:4], flush=True)


if __name__ == "__main__":
    main()
