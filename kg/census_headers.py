#!/usr/bin/env python3
"""Census step 2: metadata of each sampled file, from its first bytes, and the model card's text for minimum-version statements.
Reads 512 KB, then more only while the pre-tokenizer key has not been reached. No weights are downloaded.
Usage: census_headers.py --sample data/census_sample.jsonl --out data/census_headers.jsonl   (resumable)
"""
import argparse, json, os, re, struct, time, urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
SC = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
FM = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
CARD = re.compile(r"[^\n]{0,160}(?:llama\.cpp|llama-cpp|\bb\d{4,5}\b)[^\n]{0,200}", re.I)


class Short(Exception):
    pass


def get(url, rng=None):
    h = {"User-Agent": "gguf-census/1.0"}
    if rng:
        h["Range"] = f"bytes=0-{rng - 1}"
    for i in range(7):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60) as r:
                return r.read(rng) if rng else r.read(400000)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404, 416, 451):
                raise
            time.sleep(8 * (i + 1))
        except Exception:
            time.sleep(4 * (i + 1))
    raise RuntimeError("retries exhausted")


def parse(b, whole=False):
    p = 0

    def rd(f):
        nonlocal p
        n = struct.calcsize("<" + f)
        if p + n > len(b):
            raise Short
        v = struct.unpack_from("<" + f, b, p)[0]; p += n
        return v

    def st(L):
        nonlocal p
        n = rd(L)
        if p + n > len(b):
            raise Short
        v = b[p:p + n]; p += n
        return v.decode("utf8", "replace")
    if b[:4] != b"GGUF":
        return dict(error="not GGUF")
    p = 4; ver = rd("I")
    if ver > 1000:
        return dict(error="big-endian")
    L = "I" if ver == 1 else "Q"; nt = rd(L); nk = rd(L); kv = {}; keys = []; done = False
    try:
        for _ in range(nk):
            k = st(L); t = rd("I"); keys.append(k)
            if t == 8:
                v = st(L); kv[k] = v[:300]
            elif t == 9:
                it = rd("I"); n = rd(L)
                if it == 8:
                    q, w = p, struct.calcsize("<" + L); size = len(b); fb = int.from_bytes
                    for _ in range(n):                              # strings are skipped, not decoded
                        q += w + fb(b[q:q + w], "little")
                        if q > size:
                            raise Short
                    p = q
                elif it in SC:
                    p += n * SC[it]
                    if p > len(b):
                        raise Short
                else:
                    return dict(error=f"array of {it}")
            elif t in FM:
                kv[k] = rd(FM[t])
            else:
                return dict(error=f"value type {t}")
        done = True
    except Short:
        pass
    keep = {k: v for k, v in kv.items() if k.startswith("general.") or k in ("tokenizer.ggml.model", "tokenizer.ggml.pre")
            or re.search(r"version|minimum|requires", k) or whole and k.endswith(".expert_count")}
    keep = {k: (v[:120] if isinstance(v, str) else v) for k, v in keep.items()}
    return dict(version=ver, n_tensors=nt, n_kv=nk, kv=keep, keys=keys if done else keys[:-1], complete=done, **(dict(end=p) if whole else {}))


def one(r):
    out = {k: r[k] for k in ("id", "file", "random", "top", "createdAt", "downloads", "gated")}
    if not r["file"]:
        return dict(out, error="no model file")
    u = f"https://huggingface.co/{r['id']}/resolve/{r['sha'] or 'main'}/"
    try:
        for n in (1 << 19, 1 << 22, 1 << 24, 1 << 26):
            b = get(u + urllib.parse.quote(r["file"]), n); h = parse(b)
            if "error" in h:
                break
            m = h["kv"].get("tokenizer.ggml.model")
            if h["complete"] or "tokenizer.ggml.pre" in h["kv"] or (m and m != "gpt2") or len(b) < n:
                break
        out.update(h, bytes_read=len(b))
    except urllib.error.HTTPError as e:
        return dict(out, error=f"HTTP {e.code}")
    except Exception as e:
        return dict(out, error=f"{type(e).__name__}: {e}"[:120])
    try:
        out["card"] = [m.strip()[:360] for m in CARD.findall(get(u + "README.md").decode("utf8", "replace"))][:25]
    except Exception as e:
        out["card_error"] = str(e)[:60]
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sample", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    R = [json.loads(l) for l in open(a.sample)]
    seen = {json.loads(l)["id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    todo = [r for r in R if r["id"] not in seen]; t = time.time()
    with open(a.out, "a") as f, ThreadPoolExecutor(12) as ex:
        for i, x in enumerate(ex.map(one, todo)):
            f.write(json.dumps(x, sort_keys=True) + "\n"); f.flush()
            if i % 500 == 499:
                print(i + 1, int(time.time() - t), "s", flush=True)
    print("done", len(todo), int(time.time() - t), "s")


if __name__ == "__main__":
    main()
