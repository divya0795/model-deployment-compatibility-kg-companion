#!/usr/bin/env python3
"""LLM direct and LLM + RAG baselines (study_design.md, Methods 4-5). Runs on the Mac Studio.

Reads the prompts written by baselines/make_llm_inputs.py (fixed before any outcome is read),
answers each with greedy decoding, and stores the raw answer, the parsed verdict and token counts.
An unparseable answer is recorded as verdict null and scored as wrong. Resumable.

Usage: llm_baseline.py --inputs llm_inputs.jsonl --model gpt-oss-20b|qwen3-14b --mode direct|rag --out OUT.jsonl
"""
import argparse, json, os, sys, time

sys.path.insert(0, os.path.dirname(__file__))
from llm_common import LLM, last_json

VERDICTS = {"RUNS", "FAILS", "OOM", "DEGRADED"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["direct", "rag"], required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    done = set()
    if os.path.exists(a.out):
        done = {r["query"] for r in map(json.loads, open(a.out))}
    todo = [r for r in map(json.loads, open(a.inputs)) if r["query"] not in done]
    print(len(todo), "to do", flush=True)
    llm = LLM(a.model, max_tokens=1024)
    with open(a.out, "a") as out:
        for i, r in enumerate(todo):
            t0 = time.time()
            raw, n_in, n_out = llm(r[a.mode])
            js = last_json(raw) or {}
            v = str(js.get("verdict", "")).strip().upper()
            out.write(json.dumps(dict(query=r["query"], method=f"llm_{a.mode}_{a.model}", model=a.model, mode=a.mode,
                                      verdict=v if v in VERDICTS else None, reason=js.get("reason"), raw=raw,
                                      tokens_in=n_in, tokens_out=n_out, wall_s=round(time.time() - t0, 2))) + "\n")
            out.flush()
            if i % 50 == 0:
                print(i, round(time.time() - t0, 1), v, flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
