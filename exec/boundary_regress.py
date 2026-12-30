#!/usr/bin/env python3
"""Study R: regressions that a comparison of consecutive contracts shows. For every architecture that lost a tensor and got it back, one file with that tensor is loaded with the last release before the loss, the first and the last with it, and the first
after it. Prediction: accepted, refused, refused, accepted. Published macOS arm64 programs where they exist (nearest with the same contract state), otherwise built from source.
Usage: boundary_regress.py --work DIR [--cmake PATH] -> results/boundary_regress.jsonl"""
import argparse, hashlib, json, os, shutil, sys, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
import boundary_llama as B, boundary_build as BB, boundary_six as S
from contract import file_needs, tensor_names, violations
from tensor_names import one
H, ROOT = B.H, B.ROOT
SEARCH = {"mpt": "mpt", "phimoe": "phi-3.5-moe", "granitemoe": "granite"}                       # Hub search text for architectures without a census file that has the tensor


def events():
    """[(architecture, tensors, last release before, first with the loss, last with the loss, first after)]; losses of one architecture in one release are one event."""
    seen, ev = {}, {}; R = H.runs
    for p, (a, b, k) in enumerate(R):
        for ar, ns in H.states[k]["tensors"].items():
            for x in ns:
                q = seen.get((ar, x))
                if q is not None and q != p - 1 and x.endswith((".weight", ".bias")):
                    ev.setdefault((ar, R[q][1], R[q + 1][0], a - 1, a), []).append(x)
                seen[ar, x] = p
    return [(k[0], sorted(v), *k[1:]) for k, v in ev.items()]


def hub(arch, need):
    q = f"https://huggingface.co/api/models?filter=gguf&search={urllib.parse.quote(SEARCH[arch])}&sort=downloads&limit=100&expand[]=gguf&expand[]=siblings&expand[]=sha&expand[]=downloads"
    for m in json.load(urllib.request.urlopen(q, timeout=60)):
        if (m.get("gguf") or {}).get("architecture") != arch:
            continue
        fs = sorted((s["rfilename"] for s in m["siblings"] if s["rfilename"].endswith(".gguf") and "-of-" not in s["rfilename"] and "mmproj" not in s["rfilename"].lower() and "imatrix" not in s["rfilename"].lower()), key=lambda f: ("Q4_K_M" not in f, f))
        r = one(dict(id=m["id"], sha=m["sha"], file=fs[0])) if fs else {}
        n = frozenset(x for x in r.get("names", ()) if x.endswith((".weight", ".bias")))
        if need & n:
            return dict(id=m["id"], file=fs[0], sha=m["sha"], source="Hub search", downloads=m["downloads"]), file_needs(r, r, None, {(m["id"], fs[0]): n})[0]
    return None, None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--cmake", default="cmake"); ap.add_argument("--list", action="store_true"); a = ap.parse_args(); nm = tensor_names(); C = []
    sha = {r["id"]: r["sha"] for r in map(json.loads, open(f"{ROOT}/data/census_sample.jsonl"))}
    for r in map(json.loads, open(f"{ROOT}/data/census_headers.jsonl")):
        if not r.get("error") and (r["id"], r["file"]) in nm and "-of-" not in r["file"]:
            C.append((dict(id=r["id"], file=r["file"], sha=sha.get(r["id"]) or "main", source="census"), file_needs(r, B.TY.get(r["id"]), B.KNOWN, nm)[0]))
    C.sort(key=lambda x: hashlib.sha256(x[0]["id"].encode()).hexdigest())

    def do(e):
        arch, lost, i0, i1, i2, i3 = e; need = frozenset(lost)
        fits = lambda f: f["arch"] == arch and not violations(H.state(i0), f) and violations(H.state(i1), f) == ["tensors"] and violations(H.state(i2), f) == ["tensors"] and not violations(H.state(i3), f)
        r, f = next(((r, f) for r, f in C if f["arch"] == arch and need & f["tensors"] and fits(f)), (None, None))
        if r is None and arch in SEARCH:
            r, f = hub(arch, need)
        o = dict(architecture=arch, tensors=lost[:30], lost_in=H.names[i1], lost_on=H.date[i1], back_in=H.names[i3], back_on=H.date[i3], file=r, runs=[])
        if r is None or a.list:
            return dict(o, fits=bool(r) and fits(f))
        o["fits"] = fits(f); w = f"{a.work}/{arch}"; shutil.rmtree(w, ignore_errors=True); os.makedirs(w); path = B.prepare(r, f, w)
        for i, step in ((i0, -1), (i1, 1), (i2, -1), (i3, 1)):
            j = S.near(i, step); tag = H.names[i if j is None else j]
            if j is None:
                BB.build(tag, w, 4, a.cmake, True)
            x = S.load(S.exe_of(f"{w}/{tag}" if j is None else B.program(tag, w)), path); own = j is None
            if x["outcome"] == "program does not start":                                          # archives from b4417 to b4514 lack libllama.dylib
                shutil.rmtree(f"{w}/{tag}"); BB.build(tag, w, 4, a.cmake, True); x = S.load(S.exe_of(f"{w}/{tag}"), path); own = True
            o["runs"].append(dict(release=tag, program="built from source" if own else "published", predicted=violations(H.state(H.idx[tag]), f), **x)); shutil.rmtree(f"{w}/{tag}", ignore_errors=True)
        shutil.rmtree(w); return o
    E = events()
    with ThreadPoolExecutor(3) as ex:
        R = list(ex.map(do, E))
    for o in R:
        print(o["architecture"], o["lost_in"], o["lost_on"][:10], o["back_in"], o["back_on"][:10], o["file"] and o["file"]["id"], o["fits"], [(x["release"], x["program"], x["predicted"], x["outcome"], (x["error"] or "")[-110:]) for x in o["runs"]])
    if not a.list:
        open(f"{ROOT}/results/boundary_regress.jsonl", "w").write("".join(json.dumps(o).replace(os.path.expanduser("~"), "/Users/USER") + "\n" for o in R))


if __name__ == "__main__":
    main()
