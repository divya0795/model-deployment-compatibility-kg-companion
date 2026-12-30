#!/usr/bin/env python3
"""Which llama.cpp releases can load this GGUF file? Reads the file's header and tensor table from the Hub (no weights), infers both sides of the contract and prints the constraint with the reason for it.
Usage: resolve.py REPO FILE [--revision main]     e.g. resolve.py unsloth/Qwen3-4B-GGUF Qwen3-4B-Q4_K_M.gguf
Outside the constraint: weights, memory, the code after loading, and loader code the interpreter does not understand (it then accepts)."""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import demands as D, full_headers, loader_interp as L
from contract import DEMANDS, History, violations


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("repo"); ap.add_argument("file"); ap.add_argument("--revision", default="main"); a = ap.parse_args()
    r = full_headers.one(dict(id=a.repo, sha=a.revision, file=a.file))
    if "error" in r:
        sys.exit(r["error"])
    H = History(programs=True); f = D.needs(r); o, _, _ = D.both(r, f, H, L.Programs()); f["refused_by"] = {k: (DEMANDS[v[0]], v[1]) for k, v in o.items()}; N = len(H.rel)

    def why(i):
        s = H.state(i); v = violations(s, f)
        if "tensors" in v:
            new = sorted(f["tensors"] - s["tensors"].get(f["arch"], frozenset())); v[v.index("tensors")] = f"no code for {', '.join(new[:3])}{', ...' if len(new) > 3 else ''}"
        if v and v[0] in DEMANDS.values():
            v = [f"{v[0]}: {f['refused_by'][s['program']][1]}"]
        return ", ".join({"arch": f"unknown architecture {f['arch']}", "tokenizer": f"unknown tokenizer {f['tok']}", "pre": f"unknown pre-tokenizer {f['pre']}", "type": "unknown tensor type", "gguf_version": "container version"}.get(x, x) for x in v)

    print("needs:", ", ".join(f"{k}={len(v)} names" if k == "tensors" else f"{k}={v}" for k, v in f.items() if v and k != "refused_by")); iv = H.intervals(f); i, st = H.floor(f)
    if st == "never":
        print("no llama.cpp release up to", H.names[-1], "accepts it;", H.names[-1], "refuses it for:", why(N - 1)); return
    print(f"llama.cpp >= {H.names[i]} ({H.date[i][:10]})" + (f"; {H.names[i - 1]} refuses it for: {why(i - 1)}" if i else "; the first GGUF release") if st == "open" else f"last accepted by {H.names[iv[-1][1]]}; {H.names[iv[-1][1] + 1]} refuses it for: {why(iv[-1][1] + 1)}")
    for x, y in iv:
        print(f"  accepted {H.names[x]} .. {H.names[y]}")
    best = {}
    for l in open(os.path.join(HERE, "..", "data", "app_pins.jsonl")):
        r = json.loads(l); s = r["commit"] and H.by_hash(r["commit"])
        if s and r["app"] in ("ollama", "LocalAI", "llama-cpp-python", "LLamaSharp"):
            k = not violations(dict(s, arch=s["arch"] | set(r["patched_arch"]), pre_checked=s["pre_checked"] and not r["pre_unchecked"]), f)
            if k and r["app"] not in best:
                best[r["app"]] = r["release"] + " (" + r["date"][:10] + ")"
            elif not k:
                best.pop(r["app"], None)
    for k in ("LocalAI", "LLamaSharp", "llama-cpp-python", "ollama"):
        print(f"  {k}: from {best[k]}" if k in best else f"  {k}: no release yet")


if __name__ == "__main__":
    main()
