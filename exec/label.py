#!/usr/bin/env python3
"""Turn a run record (exit status + logs) into a verdict and a cause (study_design.md, Labels).

parse_run(rec) -> dict(status, ppl, peak_bytes, cause, cause_detail)
  status ∈ {ok, fails}; cause for failures is one of CAUSES, matched in order on the log text.
verdict(run, ref_ppl, budget_bytes, delta) -> RUNS | FAILS | OOM | DEGRADED (precedence
  FAILS > OOM > DEGRADED > RUNS).
The patterns below were written from the engines' own error strings (grep of the sampled source
trees), before any run, and are listed so the classification is auditable.
"""
import math, re

CAUSES = [
    ("unknown_arch", [r"unknown model architecture", r"unsupported model architecture",
                      r"Model type \S+ not supported", r"No module named 'mlx_lm\.models\.",
                      r"model_type .* not supported"]),
    ("unknown_pretokenizer", [r"unknown pre-tokenizer type"]),
    ("tensor_type", [r"invalid ggml type", r"tensor type \d+ .*invalid", r"unknown type",
                     r"unsupported tensor type", r"failed to read tensor info",
                     r"unsupported (quantization )?(mode|bits)", r"\[quantize\]",
                     r"Unsupported (quantization|mode)", r"Invalid (quantization )?mode",
                     r"(qmm|qmv|quantized_matmul).*(not supported|Unable|unsupported)",
                     r"Unable to load (kernel|function)"]),
    ("file_format", [r"GGUFv1 is no longer supported", r"invalid magic", r"unsupported GGUF version",
                     r"gguf_init_from_file.*failed", r"failed to load model", r"invalid gguf",
                     r"safetensors_rust\.SafetensorError", r"Unsupported safetensors",
                     r"No such file or directory: .*(config\.json|\.safetensors|tokenizer)",
                     r"No safetensors found", r"FileNotFoundError"]),
    ("missing_key", [r"key not found in model", r"missing tensor", r"wrong number of tensors",
                     r"tensor '.*' has wrong shape", r"done_getting_tensors", r"KeyError",
                     r"Missing parameters", r"Received parameters not in model",
                     r"unexpected keyword argument", r"got an unexpected", r"missing \d+ required"]),
    ("backend_op", [r"not supported by (the )?(Metal|CPU) backend", r"unsupported op",
                    r"\[metal::\w+\].*(not supported|No implementation)",
                    r"No (Metal|CPU) implementation", r"Primitive::eval_cpu", r"\[eval_cpu\]",
                    r"not implemented for the CPU", r"has no CPU implementation"]),
    ("oom_real", [r"failed to allocate", r"out of memory", r"MTLHeap", r"kIOGPUCommandBufferCallbackErrorOutOfMemory",
                  r"\[metal::malloc\]", r"Attempting to allocate"]),
    ("timeout", [r"^TIMEOUT"]),
    ("crash", [r"GGML_ASSERT", r"GGML_ABORT", r"Segmentation fault", r"Abort trap", r"signal 1[01]",
               r"libc\+\+abi", r"terminate called", r"Assertion failed"]),
]

PPL_LLAMA = re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9.]+|nan|inf)", re.I)
BUF = re.compile(r"(\w+?)(?:_Mapped|_REPACK)?\s+(?:model |KV |compute |output |RS )?(?:self )?buffer size\s*=\s*([0-9.]+)\s*MiB")
WSS = re.compile(r"recommendedMaxWorkingSetSize\s*=\s*([0-9.]+)\s*MB")


def classify(text):
    for cause, pats in CAUSES:
        for p in pats:
            m = re.search(p, text, re.M | re.I)
            if m:
                line = text[max(0, text.rfind("\n", 0, m.start()) + 1): text.find("\n", m.end())]
                return cause, line.strip()[:300]
    return "other", (text.strip().splitlines() or [""])[-1][:300]


TIME_BLOCK = re.compile(r"^\s*[0-9.]+\s+(real|user|sys)\b.*$|^\s*\d+\s+[a-z][a-z ()-]+$", re.M)
FOOTPRINT = re.compile(r"(\d+)\s+peak memory footprint")


def parse_run(rec):
    """rec: dict(engine, exit_code, timed_out, stdout, stderr)"""
    err = rec.get("stderr") or ""
    fp = FOOTPRINT.search(err)
    err = TIME_BLOCK.sub("", err)  # drop /usr/bin/time -l counters before classifying
    text = err + "\n" + (rec.get("stdout") or "")
    out = dict(status="fails", ppl=None, peak_bytes=None, cause=None, cause_detail=None,
               wss_mb=None, buffers_mib=None,
               footprint_bytes=int(fp.group(1)) if fp else None)
    m = WSS.search(text)
    if m:
        out["wss_mb"] = float(m.group(1))
    if rec["engine"] == "llama.cpp":
        bufs = [(d, float(v)) for d, v in BUF.findall(text) if d.lower() != "lora"]
        if bufs:
            out["buffers_mib"] = round(sum(v for _, v in bufs), 2)
            out["peak_bytes"] = int(out["buffers_mib"] * 2 ** 20)
        m = PPL_LLAMA.search(text)
        if m and rec["exit_code"] == 0 and not rec.get("timed_out"):
            out["status"], out["ppl"] = "ok", float(m.group(1))
    else:
        m = re.search(r"^RESULT:(\{.*\})\s*$", rec.get("stdout") or "", re.M)
        if m and rec["exit_code"] == 0 and not rec.get("timed_out"):
            r = __import__("json").loads(m.group(1))
            out["status"], out["ppl"], out["peak_bytes"] = "ok", r["ppl"], r.get("peak_bytes")
    if out["status"] == "fails":
        if rec.get("timed_out"):
            out["cause"], out["cause_detail"] = "timeout", "TIMEOUT"
        else:
            out["cause"], out["cause_detail"] = classify(text)
    return out


def budget_bytes(ram_gb, backend, wss_fraction):
    """Device classes are GiB of unified memory (a "36 GB" Mac has 36 x 2^30 bytes)."""
    if backend == "gpu":
        return wss_fraction * ram_gb * 2 ** 30
    return (ram_gb - 3) * 2 ** 30


def verdict(run, ref_ppl, budget, delta=0.10):
    if run["status"] != "ok":
        return "OOM" if run.get("cause") == "oom_real" else "FAILS"
    if run["peak_bytes"] is not None and run["peak_bytes"] > budget:
        return "OOM"
    p = run["ppl"]
    if p is None or not math.isfinite(p):
        return "DEGRADED"
    if ref_ppl is None:
        return None  # no reference: unlabelled, reported
    if p / ref_ppl > 1 + delta:
        return "DEGRADED"
    return "RUNS"
