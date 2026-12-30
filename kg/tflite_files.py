#!/usr/bin/env python3
"""Study E2, collection: 500 public Hub repositories with a .tflite file (simple random sample, seed 4102), one file each by hash. Reads the operator codes and the
`min_runtime_version` metadata by range request; no weights are kept.  Usage: tflite_files.py --frame FRAME.jsonl   -> data/tflite_files.jsonl"""
import argparse, hashlib, json, os, random, re, struct, time, urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); BLOCK = 1 << 16
URL = "https://huggingface.co/api/models?filter=tflite&limit=1000&sort=createdAt&direction=-1&expand[]=createdAt&expand[]=downloads&expand[]=gated&expand[]=sha&expand[]=siblings"


def fetch(rq, tries=6):
    for i in range(tries):
        try:
            with urllib.request.urlopen(rq, timeout=60) as r:
                return r.read(), r.headers
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404, 416):
                raise
            time.sleep(5 * 2 ** i)
        except OSError:
            time.sleep(5 * 2 ** i)
    raise RuntimeError("no answer")


class Remote:
    """Random access to a remote file, in blocks."""
    def __init__(self, url):
        self.u, self.b = url, {}; self.block(0)

    def block(self, k):
        if k not in self.b:
            n = 16 if k == 0 else 1
            d, h = fetch(urllib.request.Request(self.u, headers={"Range": f"bytes={k * BLOCK}-{(k + n) * BLOCK - 1}", "User-Agent": "tflite-census/1.0"}))
            if k == 0:
                self.size = int((h.get("Content-Range") or f"/{len(d)}").split("/")[1])
            for i in range(n):
                self.b[k + i] = d[i * BLOCK:(i + 1) * BLOCK]
        return self.b[k]

    def at(self, p, n):
        if p < 0 or p + n > self.size:
            raise ValueError("offset outside the file")
        return b"".join(self.block(k)[max(0, p - k * BLOCK):p + n - k * BLOCK] for k in range(p // BLOCK, (p + n - 1) // BLOCK + 1))

    def num(self, p, f):
        return struct.unpack("<" + f, self.at(p, struct.calcsize(f)))[0]

    def field(self, t, i):
        v = t - self.num(t, "i"); o = self.num(v + 4 + 2 * i, "H") if 4 + 2 * i < self.num(v, "H") else 0
        return t + o if o else None

    def ref(self, t, i):
        p = self.field(t, i); return p + self.num(p, "I") if p else None

    def vec(self, p):
        return [p + 4 + 4 * i + self.num(p + 4 + 4 * i, "I") for i in range(self.num(p, "I"))] if p else []

    def text(self, p):
        return self.at(p + 4, self.num(p, "I")).decode("utf8", "replace") if p else None


def read(url):
    r = Remote(url)
    if r.at(4, 4) != b"TFL3":
        return dict(size=r.size, error="not a TFL3 file")
    m = r.num(0, "I"); ops = []
    for t in r.vec(r.ref(m, 1)):
        a, c, v, b = (r.field(t, i) for i in range(4)); a, b = r.num(a, "b") if a else 0, r.num(b, "i") if b else 0
        ops.append([max(a, b), r.num(v, "i") if v else 1, r.text(r.ref(t, 1)) if c else None])
    out = dict(size=r.size, ops=ops, metadata=[], min_runtime_version=None, description=(r.text(r.ref(m, 3)) or "")[:80]); buf = r.ref(m, 4)
    for t in r.vec(r.ref(m, 6)):
        n = r.text(r.ref(t, 0)); i = r.field(t, 1); out["metadata"].append(n)
        if n == "min_runtime_version":
            p = buf + 4 + 4 * (r.num(i, "I") if i else 0); d = r.ref(p + r.num(p, "I"), 0); out[n] = r.text(d).split("\0")[0] if d else None
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--frame", required=True); a = ap.parse_args()
    if not os.path.exists(a.frame):
        u, n = URL, 0
        with open(a.frame + ".part", "w") as f:
            while u:
                d, h = fetch(urllib.request.Request(u, headers={"User-Agent": "tflite-census/1.0"})); d = json.loads(d); n += len(d)
                for x in d:
                    f.write(json.dumps(dict(id=x["id"], createdAt=x["createdAt"], sha=x.get("sha"), downloads=x.get("downloads"), gated=x.get("gated"),
                                            tflite=[s["rfilename"] for s in x.get("siblings") or [] if s["rfilename"].lower().endswith(".tflite")])) + "\n")
                m = re.search(r'<([^>]+)>; rel="next"', h.get("Link") or ""); u = m[1] if m else None
        os.replace(a.frame + ".part", a.frame)
    F = {r["id"]: r for r in map(json.loads, open(a.frame)) if r["tflite"]}; ids = sorted(F); S = sorted(random.Random(4102).sample(ids, 500))
    print(sum(1 for _ in open(a.frame)), "tagged,", len(ids), "with a .tflite file")

    def one(i):
        r = F[i]; g = min(r["tflite"], key=lambda g: hashlib.sha256(f"4102|{i}|{g}".encode()).hexdigest()); o = dict(id=i, sha=r["sha"], createdAt=r["createdAt"], downloads=r["downloads"], gated=r["gated"], n_files=len(r["tflite"]), file=g, frame=len(ids))
        try:
            return dict(o, **read(f"https://huggingface.co/{i}/resolve/{r['sha'] or 'main'}/{urllib.parse.quote(g)}"))
        except Exception as e:
            return dict(o, error=f"{type(e).__name__}: {e}"[:120])
    with ThreadPoolExecutor(8) as ex, open(f"{ROOT}/data/tflite_files.jsonl", "w") as f:
        for r in ex.map(one, S):
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
