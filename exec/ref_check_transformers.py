#!/usr/bin/env python3
"""Pre-registered check of the reference perplexities (study_design.md, Labels: "Checked against a
Hugging Face transformers fp32 computation for at least three <=3B models"). Run late, on
2026-12-25, after review round 1 found it missing. It runs a model on the Studio CPU, so it
belongs on the Studio, never the laptop.

Same text (data/eval_text.txt), same protocol as the harness: CTX-token chunks, the second half of
each chunk scored, PPL = exp(mean NLL). Two tokenisations are reported, one per engine family:
  llama:  text tokenised without special tokens; when the tokenizer adds a BOS token, the first
          token of every chunk is replaced by BOS (what llama-perplexity does);
  mlx:    tokenizer.encode(text) once, special tokens included (what exec/run_mlx.py does).
Weights are loaded in float32 from the original repository, at --revision when given. The
2026-12-26 runs passed none and took refs/main; the commits they resolved to are recorded in
results/refcheck/revisions.json.

Usage: ref_check_transformers.py --repo ORG/NAME --revision SHA --text eval_text.txt --out out.json
"""
import argparse, json, math, platform, time

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--revision", default=None)
ap.add_argument("--text", required=True)
ap.add_argument("--ctx", type=int, default=2048)
ap.add_argument("--chunks", type=int, default=3)
ap.add_argument("--out", required=True)
a = ap.parse_args()

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained(a.repo, revision=a.revision)
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(a.repo, revision=a.revision, torch_dtype=torch.float32)
model.eval()
t_load = time.time() - t0
text = open(a.text, encoding="utf8").read()


def ppl(chunks):
    nll, n = 0.0, 0
    half = a.ctx // 2
    for ch in chunks:
        ids = torch.tensor([ch])
        logits = model(ids).logits[0].float()
        lp = torch.log_softmax(logits[half - 1:a.ctx - 1], dim=-1)
        tgt = ids[0, half:a.ctx]
        nll -= lp.gather(1, tgt[:, None]).sum().item()
        n += len(tgt)
    return math.exp(nll / n), n


plain = tok(text, add_special_tokens=False)["input_ids"]
with_special = tok(text)["input_ids"]
adds_bos = tok.bos_token_id is not None and with_special[:1] == [tok.bos_token_id]
need = a.ctx * a.chunks
assert len(plain) >= need and len(with_special) >= need, "text too short"
res = dict(repo=a.repo, revision=a.revision, transformers=transformers.__version__, torch=torch.__version__,
           machine=platform.machine(), dtype="float32", load_s=round(t_load, 1), adds_bos=adds_bos)
ch = [plain[c * a.ctx:(c + 1) * a.ctx] for c in range(a.chunks)]
if adds_bos:
    ch = [[tok.bos_token_id] + x[1:] for x in ch]
t1 = time.time()
res["llama_protocol"] = dict(zip(("ppl", "scored"), ppl(ch)))
res["mlx_protocol"] = dict(zip(("ppl", "scored"), ppl([with_special[c * a.ctx:(c + 1) * a.ctx]
                                                       for c in range(a.chunks)])))
res["eval_s"] = round(time.time() - t1, 1)
res["resolved_commit"] = getattr(model.config, "_commit_hash", None)
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps(res))
