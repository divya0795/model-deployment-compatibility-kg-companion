#!/usr/bin/env python3
"""Second reader, step 1: every public repository on the Hugging Face Hub with the `transformers` tag, newest first (id, creation date, downloads, gated).
Usage: frame.py --out FRAME.jsonl   (resumable: continues before the oldest repository in the file)"""
import argparse, json, os, re, time, urllib.error, urllib.parse, urllib.request
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
BASE = "https://huggingface.co/api/models?filter=transformers&sort=createdAt&direction=-1&limit=1000&expand[]=createdAt&expand[]=downloads&expand[]=gated"
u = BASE
if os.path.exists(a.out):
    import base64
    last = json.loads(open(a.out).read().rstrip().rsplit("\n", 1)[-1])["_id"]
    u = BASE + "&cursor=" + urllib.parse.quote(base64.b64encode(json.dumps({"_id": {"$lt": last}}).encode()).decode())
n = 0
with open(a.out, "a") as f:
    while u:
        try:
            r = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python-urllib"}), timeout=90); d = json.load(r)
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
            print("retry", str(e)[:80], flush=True); time.sleep(60 if getattr(e, "code", 0) == 429 else 15); continue
        for x in d: f.write(json.dumps({k: x.get(k) for k in ("_id", "id", "createdAt", "downloads", "gated")}) + "\n")
        f.flush(); n += len(d); m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link") or ""); u = m and m.group(1)
        if n % 50000 == 0: print(n, d[-1]["createdAt"], flush=True)
        q = re.search(r"r=(\d+);t=(\d+)", r.headers.get("RateLimit") or "")
        if q and int(q[1]) < 5: time.sleep(int(q[2]) + 1)
print("done", n)
