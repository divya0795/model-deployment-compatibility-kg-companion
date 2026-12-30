#!/usr/bin/env python3
"""Census of GGUF repositories on the Hugging Face Hub (design/contract_study_design.md, C), step 1: frame and sample.
Lists every public model repository with the `gguf` tag (id, dates, downloads, .gguf file names), draws a simple random
sample of 3,000 and the 500 most downloaded (seed 4102), and picks one model file per sampled repository by hash.
Usage: census_sample.py --frame FRAME.jsonl --out data/census_sample.jsonl   (the frame is reused if it exists)
"""
import argparse, hashlib, json, os, random, re, time, urllib.request

URL = ("https://huggingface.co/api/models?filter=gguf&limit=1000&sort=createdAt&direction=-1"
       "&expand[]=createdAt&expand[]=downloads&expand[]=gated&expand[]=lastModified&expand[]=sha&expand[]=siblings")
SKIP = re.compile(r"mmproj|imatrix|adapter|lora|control[-_]?vector", re.I)


def listing(path):
    u, n = URL, 0
    with open(path + ".part", "w") as f:
        while u:
            for i in range(10):
                try:
                    with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "gguf-census/1.0"}), timeout=120) as r:
                        d = json.load(r); link = r.headers.get("Link") or ""; rl = r.headers.get("ratelimit") or ""
                    break
                except Exception as e:
                    print("retry", e, flush=True); time.sleep(20 * (i + 1))
            else:
                raise SystemExit("listing failed")
            for x in d:
                g = [s["rfilename"] for s in x.get("siblings") or [] if s["rfilename"].lower().endswith(".gguf")]
                f.write(json.dumps(dict(id=x["id"], createdAt=x["createdAt"], lastModified=x.get("lastModified"), sha=x.get("sha"),
                                        downloads=x.get("downloads"), gated=x.get("gated"), gguf=g)) + "\n")
            n += len(d)
            m = re.search(r'<([^>]+)>; rel="next"', link); u = m.group(1) if m else None
            q = re.search(r"r=(\d+);t=(\d+)", rl)
            if q and int(q[1]) < 10:
                time.sleep(int(q[2]) + 1)
    os.replace(path + ".part", path); print("frame", n)


def pick(r):
    c = [g for g in r["gguf"] if not SKIP.search(g) and not (re.search(r"-(\d{5})-of-\d{5}", g) and "-00001-of-" not in g)]
    return min(c, key=lambda g: hashlib.sha256(f"4102|{r['id']}|{g}".encode()).hexdigest()) if c else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--frame", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    if not os.path.exists(a.frame):
        listing(a.frame)
    F = {}
    for l in open(a.frame):
        r = json.loads(l); F.setdefault(r["id"], r)
    ids = sorted(F); rnd = set(random.Random(4102).sample(ids, 3000))
    top = set(sorted(ids, key=lambda i: (-(F[i]["downloads"] or 0), i))[:500])
    with open(a.out, "w") as f:
        for i in sorted(rnd | top):
            r = F[i]; n = len(r.pop("gguf_all", r["gguf"]))
            f.write(json.dumps(dict(id=i, random=i in rnd, top=i in top, createdAt=r["createdAt"], lastModified=r["lastModified"], sha=r["sha"],
                                    downloads=r["downloads"], gated=r["gated"], n_gguf=n, file=pick(r)), sort_keys=True) + "\n")
    print(len(ids), "repositories in the frame;", len(rnd | top), "sampled;", len(rnd & top), "in both")


if __name__ == "__main__":
    main()
