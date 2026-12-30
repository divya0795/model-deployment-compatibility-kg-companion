#!/usr/bin/env python3
"""Study P: GGUF repositories created from 2026-12-22 on that are not in the census sample, in the order of the SHA-256 of "P:" and the name; one file of each as in the census; gated ones are left out. The first 130 are written, and the first 100 whose header can be read are used.
Usage: recent_sample.py --out FILE   -> JSON lines {id, sha, file, createdAt}; then full_headers.py --list FILE --out HEADERS"""
import argparse, hashlib, json, os, re, urllib.request
from census_sample import URL, pick
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); FROM = "2026-12-22"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); u, R = URL, {}; known = {json.loads(l)["id"] for l in open(f"{ROOT}/data/census_sample.jsonl")}
    while u:
        with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "gguf-census/1.0"}), timeout=120) as r:
            d = json.load(r); m = re.search(r'<([^>]+)>; rel="next"', r.headers.get("Link") or "")
        R.update({x["id"]: x for x in d if x["createdAt"] >= FROM}); u = m.group(1) if m and d[-1]["createdAt"] >= FROM else None
    out = []
    for i in sorted(set(R) - known, key=lambda i: hashlib.sha256(f"P:{i}".encode()).hexdigest()):
        x = R[i]; f = pick(dict(id=i, gguf=[s["rfilename"] for s in x.get("siblings") or [] if s["rfilename"].lower().endswith(".gguf")]))
        if f and not x.get("gated"):
            out.append(dict(id=i, sha=x.get("sha"), file=f, createdAt=x["createdAt"]))
    print(len(R), "repositories created from", FROM, "|", len(set(R) & known), "in the census |", len(out), "with an open file"); open(a.out, "w").writelines(json.dumps(x) + "\n" for x in out[:130])
