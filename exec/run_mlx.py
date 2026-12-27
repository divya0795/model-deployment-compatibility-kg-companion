#!/usr/bin/env python3
"""Score one MLX artifact on one mlx-lm stack and one device (runs INSIDE that stack's venv).

Mirrors llama-perplexity: the text is tokenised once, cut into CTX-token chunks, each chunk is fed
in BATCH-token blocks through a KV cache (llama-perplexity's -b 512), and the negative
log-likelihood of the second half of each chunk is averaged; PPL = exp(mean NLL). Feeding blocks
keeps peak memory at weights + KV cache + one block of logits, as in deployment, so the measured
peak is comparable with llama.cpp's buffers.
Written against the oldest API in the sample (mlx-lm 0.15, mlx 0.15) and the newest; it uses only
`mlx_lm.load`, `model(inputs)` and `mx` primitives that exist across that range.

Prints one JSON line prefixed with RESULT: (ppl, tokens scored, peak memory bytes, timings).
Any exception propagates (non-zero exit), so label.py classifies it from stderr.
"""
import argparse, json, math, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--text", required=True)
ap.add_argument("--device", choices=["gpu", "cpu"], required=True)
ap.add_argument("--ctx", type=int, default=2048)
ap.add_argument("--chunks", type=int, default=3)
ap.add_argument("--batch", type=int, default=512)
a = ap.parse_args()

import mlx.core as mx

if a.device == "cpu":
    mx.set_default_device(mx.cpu)
else:
    mx.set_default_device(mx.gpu)

import mlx_lm

ver = getattr(mlx_lm, "__version__", None)
print(f"INFO mlx={mx.__version__} mlx_lm={ver} device={a.device}", file=sys.stderr, flush=True)


def peak():
    for f in (getattr(mx, "get_peak_memory", None), getattr(getattr(mx, "metal", None), "get_peak_memory", None)):
        if f:
            try:
                return int(f())
            except Exception:
                pass
    return None


t0 = time.time()
model, tok = mlx_lm.load(a.model)
t_load = time.time() - t0
print(f"INFO loaded in {t_load:.1f}s", file=sys.stderr, flush=True)

text = open(a.text, encoding="utf8").read()
ids = tok.encode(text)
need = a.ctx * a.chunks
if len(ids) < need:
    raise SystemExit(f"text too short: {len(ids)} tokens < {need}")

def make_cache(model):
    """KV cache across mlx-lm versions: make_prompt_cache (>=0.20), make_kv_caches (0.18-0.19),
    KVCache(head_dim, n_kv_heads) per layer (0.15)."""
    try:
        from mlx_lm.models.cache import make_prompt_cache
        return make_prompt_cache(model)
    except ImportError:
        pass
    if hasattr(model, "make_cache"):
        return model.make_cache()
    try:
        from mlx_lm.utils import make_kv_caches
        return make_kv_caches(model)
    except ImportError:
        from mlx_lm.models.base import KVCache
        kv = model.n_kv_heads
        kv = [kv] * len(model.layers) if isinstance(kv, int) else kv
        return [KVCache(model.head_dim, n) for n in kv]


nll, n = 0.0, 0
first = a.ctx // 2
t1 = time.time()
for c in range(a.chunks):
    chunk = ids[c * a.ctx:(c + 1) * a.ctx]
    cache = make_cache(model)
    for b0 in range(0, a.ctx, a.batch):
        blk = chunk[b0:b0 + a.batch]
        logits = model(mx.array(blk)[None], cache=cache).astype(mx.float32)
        # position i predicts token i+1; score targets at absolute positions >= first
        lo = max(first, b0 + 1)
        hi = min(a.ctx, b0 + len(blk) + 1)
        if lo < hi:
            pos = mx.arange(lo - 1 - b0, hi - 1 - b0)
            tgt = mx.array(chunk[lo:hi])
            lg = logits[0][pos]
            lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
            sel = mx.take_along_axis(lp, tgt[:, None], axis=-1)
            nll -= float(mx.sum(sel).item())
            n += hi - lo
        del logits
    print(f"INFO chunk {c} running ppl {math.exp(nll / n) if math.isfinite(nll / n) else float('nan'):.4f}",
          file=sys.stderr, flush=True)
t_eval = time.time() - t1
mean = nll / n
ppl = math.exp(mean) if math.isfinite(mean) and mean < 700 else float("inf")
print("RESULT:" + json.dumps(dict(ppl=ppl, mean_nll=mean, scored=n, text_tokens=len(ids),
                                  peak_bytes=peak(), load_s=round(t_load, 2), eval_s=round(t_eval, 2),
                                  mlx=mx.__version__, mlx_lm=ver)), flush=True)
