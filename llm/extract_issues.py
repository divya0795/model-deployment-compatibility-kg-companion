#!/usr/bin/env python3
"""Issue-fact extraction with a local LLM (study_design.md, Issue facts). Runs on the Mac Studio.

Each issue opened before T and closed by a fix merged before T is given to the model with a fixed prompt and a
fixed JSON schema. Output: one JSON line per issue with the raw answer, the parsed fields and token
counts (RQ4). Resumable. Mechanical validation is a separate step (kg/validate_issues.py).

Usage: extract_issues.py --issues issues.jsonl --model gpt-oss-20b|qwen3-14b --out OUT.jsonl
"""
import argparse, json, os, sys, time

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kg"))
from llm_common import LLM, last_json
from validate_issues import fix_date

T = "2026-01-01"
BODY_CHARS = 6000

PROMPT = """You read one GitHub issue from the {repo} repository and extract a compatibility fact,
if the issue reports one. A compatibility fact says that a model architecture, or a quantization /
tensor type, fails to load or run, or runs with clearly wrong output (garbage text, very high
perplexity, broken tokenization), in this engine.

Return only a JSON object with these keys:
  "relevant": true if the issue reports such a fact about the engine itself, else false
  "arch": the model architecture as the engine names it (for llama.cpp the GGUF general.architecture
          string such as "llama", "qwen2", "gemma3"; for mlx-lm the config.json model_type such as
          "qwen2", "phi3"), lowercase, or null
  "quant": the quantization or tensor type involved (for llama.cpp a ggml type such as "Q4_K",
           "IQ2_XXS", "BF16", "MXFP4"; for mlx-lm a mode or bit width such as "mxfp4", "3bit"), or null
  "backend": "metal", "cpu", "cuda", "vulkan", "sycl", "rocm", "other", or null if not specific
  "symptom": "fails" (does not load or crashes) or "degraded" (runs, output wrong), or null
  "first_affected_release": a release tag or version the reporter says first shows the problem
          (e.g. "b4406", "0.21.0"), or null

Issue title: {title}
Labels: {labels}
Opened: {created}
Body:
{body}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--issues", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    done = set()
    if os.path.exists(a.out):
        done = {(r["repo"], r["number"]) for r in map(json.loads, open(a.out))}
    # Only issues that can pass mechanical validation rule 1 (closed by a fix merged before T) are
    # sent to the model; the other rules are applied after extraction. Same valid set, less compute.
    issues = [r for r in map(json.loads, open(a.issues)) if r["created"] < T and fix_date(r)]
    todo = [r for r in issues if (r["repo"], r["number"]) not in done]
    print(f"{len(issues)} eligible, {len(todo)} to do", flush=True)
    llm = LLM(a.model, max_tokens=1024)
    with open(a.out, "a") as out:
        for i, r in enumerate(todo):
            t0 = time.time()
            body = (r.get("body") or "")[:BODY_CHARS]
            raw, n_in, n_out = llm(PROMPT.format(repo=r["repo"], title=r["title"], labels=", ".join(r.get("labels", [])),
                                                 created=r["created"][:10], body=body))
            out.write(json.dumps(dict(repo=r["repo"], number=r["number"], model=a.model, raw=raw,
                                      parsed=last_json(raw), tokens_in=n_in, tokens_out=n_out,
                                      wall_s=round(time.time() - t0, 2))) + "\n")
            out.flush()
            if i % 50 == 0:
                print(i, r["repo"], r["number"], round(time.time() - t0, 1), flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
