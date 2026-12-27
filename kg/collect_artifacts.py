#!/usr/bin/env python3
"""Static facts about each selected artifact, read from the Hub without downloading weights.

GGUF: the file header (format version, metadata KV pairs, tensor table) is parsed over HTTP range
requests at the pinned commit. Kept: general.architecture, general.file_type, tokenizer model and
pre-tokenizer, context length, layer/head/embedding sizes, tensor type ids and counts, total
parameters, header byte length.
MLX: config.json at the pinned commit (model_type, quantization block, sizes) and the JSON header
of every safetensors shard (dtypes, parameter count).

Usage: collect_artifacts.py --artifacts companion/data/artifacts.jsonl --out companion/data/artifact_facts.jsonl
Resumable: artifacts already present in --out are skipped.
"""
import argparse, json, os, struct, sys, time, urllib.request

HUB = "https://huggingface.co"
UA = {"User-Agent": "idea4102-kg-collector/1.0"}


def get(url, start=None, end=None, tries=5):
    h = dict(UA)
    if start is not None:
        h["Range"] = f"bytes={start}-{end}"
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as r:
                return r.read()
        except Exception as e:
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))


class RangeReader:
    def __init__(self, url, chunk=4 << 20):
        self.url, self.chunk, self.buf, self.pos, self.fetched = url, chunk, b"", 0, 0

    def need(self, n):
        while len(self.buf) < self.pos + n:
            data = get(self.url, len(self.buf), len(self.buf) + self.chunk - 1)
            if not data:
                raise EOFError("unexpected end of GGUF header")
            self.buf += data
            self.fetched += len(data)

    def read(self, n):
        self.need(n)
        b = self.buf[self.pos:self.pos + n]
        self.pos += n
        return b

    def u(self, fmt):
        n = struct.calcsize(fmt)
        return struct.unpack("<" + fmt, self.read(n))[0]


SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def read_str(r, lenfmt):
    n = r.u(lenfmt)
    return r.read(n).decode("utf8", "replace")


def read_val(r, t, lenfmt, keep_arrays):
    if t in SCALAR:
        return r.u(SCALAR[t])
    if t == 8:
        return read_str(r, lenfmt)
    if t == 9:
        it = r.u("I")
        n = r.u(lenfmt)
        if it in SCALAR and not keep_arrays:
            r.read(n * struct.calcsize(SCALAR[it]))
            return {"array_of": it, "len": n}
        vals = [read_val(r, it, lenfmt, False) for _ in range(n)]
        return vals if keep_arrays else {"array_of": it, "len": n}
    raise ValueError(f"unknown GGUF value type {t}")


KEEP = ("general.architecture", "general.file_type", "general.quantization_version", "general.name",
        "general.size_label", "tokenizer.ggml.model", "tokenizer.ggml.pre")
KEEP_SUFFIX = (".context_length", ".block_count", ".embedding_length", ".attention.head_count",
               ".attention.head_count_kv", ".attention.key_length", ".attention.value_length",
               ".expert_count", ".expert_used_count", ".rope.scaling.type", ".attention.sliding_window",
               ".vocab_size", ".feed_forward_length")


def gguf_header(url):
    r = RangeReader(url)
    if r.read(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    ver = r.u("I")
    lenfmt = "I" if ver == 1 else "Q"
    n_t = r.u(lenfmt)
    n_kv = r.u(lenfmt)
    kv, keys = {}, []
    for _ in range(n_kv):
        k = read_str(r, lenfmt)
        t = r.u("I")
        v = read_val(r, t, lenfmt, keep_arrays=False)
        keys.append(k)
        if k in KEEP or k.endswith(KEEP_SUFFIX):
            kv[k] = v if not isinstance(v, dict) else v.get("len")
        if k == "tokenizer.ggml.tokens":
            kv["vocab_n"] = v["len"] if isinstance(v, dict) else len(v)
    types, params = {}, 0
    for _ in range(n_t):
        read_str(r, lenfmt)
        nd = r.u("I")
        dims = [r.u(lenfmt) for _ in range(nd)]
        tt = r.u("I")
        r.u("Q")
        n = 1
        for d in dims:
            n *= d
        params += n
        types[str(tt)] = types.get(str(tt), 0) + 1
    return dict(gguf_version=ver, n_tensors=n_t, n_kv=n_kv, kv=kv, keys=sorted(set(keys)),
                tensor_type_ids=types, tensor_params=params, header_bytes=r.pos,
                fetched_bytes=r.fetched)


def mlx_facts(repo, sha):
    cfg = json.loads(get(f"{HUB}/{repo}/resolve/{sha}/config.json"))
    files = json.loads(get(f"{HUB}/api/models/{repo}/tree/{sha}"))
    names = [f["path"] for f in files if f.get("type") == "file"]
    dtypes, params = {}, 0
    for n in sorted(x for x in names if x.endswith(".safetensors")):
        url = f"{HUB}/{repo}/resolve/{sha}/{n}"
        hlen = struct.unpack("<Q", get(url, 0, 7))[0]
        hdr = json.loads(get(url, 8, 8 + hlen - 1))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            dtypes[v["dtype"]] = dtypes.get(v["dtype"], 0) + 1
            p = 1
            for d in v["shape"]:
                p *= d
            params += p
    keep = {k: cfg.get(k) for k in ("model_type", "architectures", "hidden_size", "num_hidden_layers",
                                    "num_attention_heads", "num_key_value_heads", "head_dim",
                                    "max_position_embeddings", "vocab_size", "sliding_window",
                                    "num_local_experts", "num_experts", "rope_scaling",
                                    "tie_word_embeddings", "torch_dtype")}
    text_cfg = cfg.get("text_config") or {}
    for k in ("model_type", "hidden_size", "num_hidden_layers", "num_attention_heads",
              "num_key_value_heads", "head_dim", "max_position_embeddings", "vocab_size"):
        if keep.get(k) is None and k in text_cfg:
            keep[k] = text_cfg[k]
            keep[f"{k}_from_text_config"] = True
    q = cfg.get("quantization") or cfg.get("quantization_config")
    return dict(config=keep, quantization=q, files=names, st_dtypes=dtypes, st_stored_elems=params,
                has_tokenizer=any(n in names for n in ("tokenizer.json", "tokenizer.model")),
                config_keys=sorted(cfg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["artifact_id"] for l in open(a.out)}
    arts = [json.loads(l) for l in open(a.artifacts)]
    with open(a.out, "a") as out:
        for x in arts:
            if x["artifact_id"] in done:
                continue
            t0 = time.time()
            try:
                if x["format"] == "gguf":
                    url = f"{HUB}/{x['repo']}/resolve/{x['sha']}/{x['files'][0]}"
                    facts = gguf_header(url)
                else:
                    facts = mlx_facts(x["repo"], x["sha"])
                err = None
            except Exception as e:
                facts, err = None, f"{type(e).__name__}: {e}"
            rec = dict(artifact_id=x["artifact_id"], format=x["format"], facts=facts, error=err,
                       wall_s=round(time.time() - t0, 2))
            out.write(json.dumps(rec, sort_keys=True) + "\n")
            out.flush()
            print(x["artifact_id"], "ok" if not err else err, rec["wall_s"], file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
